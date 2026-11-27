"""
MultiCellEnv – Multi-agent cellular world with Player-as-God interface.

Cells can move, eat, store food, build structures, clean toxins, and divide.
The external "god" (player or training curriculum) can inject resources,
change temperature, spawn toxins, create safe zones, and trigger events.
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field


@dataclass
class Cell:
    id: int
    x: int
    y: int
    energy: float = 90.0
    health: float = 100.0
    age: float = 0.0
    metabolism: float = 1.0
    efficiency: float = 1.0
    toxin_resist: float = 0.0
    heat_resist: float = 0.0
    cold_resist: float = 0.0
    alive: bool = True


class MultiCellEnv(gym.Env):
    """
    Multi-agent environment.

    For training simplicity we currently expose a single observation/action
    that belongs to a "focus" agent, while the full colony lives in the world.
    This makes it easy to train with normal PPO. Later we can switch to
    proper multi-agent libraries (PettingZoo + MAPPO etc.).

    God methods are public and can be called at any time from outside.
    """

    metadata = {"render_modes": ["human"], "render_fps": 8}

    # Actions (per cell)
    # 0 Stay
    # 1-4 Move N/S/E/W
    # 5 Eat
    # 6 Store food in current cell
    # 7 Build structure
    # 8 Clean toxins
    # 9 Divide
    N_ACTIONS = 10

    def __init__(self, config: Optional[Dict[str, Any]] = None, render_mode: Optional[str] = None):
        super().__init__()
        self.config = config or {}
        env_cfg = self.config.get("env", {})
        reward_cfg = self.config.get("reward", {})

        self.grid_size = int(env_cfg.get("grid_size", 24))
        self.max_steps = int(env_cfg.get("max_steps", 1500))
        self.n_agents = int(env_cfg.get("n_agents", 8))
        self.max_agents = int(env_cfg.get("max_agents", 30))
        self.initial_energy = float(env_cfg.get("initial_energy", 90.0))
        self.initial_health = float(env_cfg.get("initial_health", 100.0))
        self.base_metabolism = float(env_cfg.get("base_metabolism", 0.35))
        self.division_threshold = float(env_cfg.get("division_energy_threshold", 95.0))
        self.food_spawn_rate = float(env_cfg.get("food_spawn_rate", 0.04))
        self.toxin_spawn_rate = float(env_cfg.get("toxin_spawn_rate", 0.015))
        self.temp_comfort = float(env_cfg.get("temperature_comfort", 25.0))
        self.temp_range = float(env_cfg.get("temperature_range", 12.0))
        self.build_cost = float(env_cfg.get("structure_build_cost", 25.0))
        self.store_amount = float(env_cfg.get("store_amount", 15.0))

        # Rewards
        self.r = reward_cfg

        # Spaces (focus agent)
        # obs: energy, health, age, local_temp, local_toxin, local_food,
        #      food_dx, food_dy, n_nearby_cells, n_structures_nearby,
        #      metabolism, efficiency, toxin_resist, heat_resist, cold_resist
        self.observation_space = spaces.Box(low=-2.0, high=3.0, shape=(15,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.N_ACTIONS)

        self.render_mode = render_mode
        self.cells: List[Cell] = []
        self.focus_idx = 0
        self.steps = 0

        # World grids
        self.food: np.ndarray = None
        self.stored: np.ndarray = None      # food that cells have deliberately stored
        self.toxin: np.ndarray = None
        self.temperature: np.ndarray = None
        self.structure: np.ndarray = None   # 0 = none, 1 = basic shelter/storage

        self._init_world()

    # ------------------------------------------------------------------
    # World & Cell management
    # ------------------------------------------------------------------
    def _init_world(self):
        s = self.grid_size
        self.food = np.zeros((s, s), dtype=np.float32)
        self.stored = np.zeros((s, s), dtype=np.float32)
        self.toxin = np.zeros((s, s), dtype=np.float32)
        self.temperature = np.full((s, s), self.temp_comfort, dtype=np.float32)
        self.structure = np.zeros((s, s), dtype=np.float32)

        self.cells = []
        for i in range(self.n_agents):
            self._spawn_cell(i)

        # Initial resources
        self._spawn_food(n=12)
        self._spawn_toxin(n=4)

        self.steps = 0
        self.focus_idx = 0

    def _spawn_cell(self, cell_id: int, x: Optional[int] = None, y: Optional[int] = None) -> Cell:
        if x is None:
            x = np.random.randint(0, self.grid_size)
        if y is None:
            y = np.random.randint(0, self.grid_size)
        cell = Cell(
            id=cell_id,
            x=x,
            y=y,
            energy=self.initial_energy + np.random.uniform(-10, 10),
            health=self.initial_health,
        )
        self.cells.append(cell)
        return cell

    def _spawn_food(self, n: int = 1, amount: Optional[float] = None):
        for _ in range(n):
            fx = np.random.randint(0, self.grid_size)
            fy = np.random.randint(0, self.grid_size)
            val = amount if amount is not None else np.random.uniform(12.0, 35.0)
            self.food[fx, fy] += val

    def _spawn_toxin(self, n: int = 1, intensity: Optional[float] = None):
        for _ in range(n):
            tx = np.random.randint(0, self.grid_size)
            ty = np.random.randint(0, self.grid_size)
            val = intensity if intensity is not None else np.random.uniform(8.0, 25.0)
            self.toxin[tx, ty] += val

    # ------------------------------------------------------------------
    # God Interface (Player controls these)
    # ------------------------------------------------------------------
    def god_drop_food(self, amount: float = 40.0, x: Optional[int] = None, y: Optional[int] = None):
        """Drop food at a location (or random)."""
        if x is None or y is None:
            self._spawn_food(n=1, amount=amount)
        else:
            x = int(np.clip(x, 0, self.grid_size - 1))
            y = int(np.clip(y, 0, self.grid_size - 1))
            self.food[x, y] += amount

    def god_set_global_temperature(self, temp: float):
        """Set baseline temperature for the whole world."""
        self.temperature[:, :] = temp

    def god_spawn_toxin(self, intensity: float = 35.0, x: Optional[int] = None, y: Optional[int] = None, radius: int = 1):
        """Create a toxic zone."""
        if x is None:
            x = np.random.randint(0, self.grid_size)
        if y is None:
            y = np.random.randint(0, self.grid_size)
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    dist = abs(dx) + abs(dy)
                    self.toxin[nx, ny] += intensity * (1.0 - dist / (radius + 1))

    def god_create_safe_zone(self, x: int, y: int, radius: int = 3):
        """Lower toxins and stabilize temperature in an area."""
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    self.toxin[nx, ny] *= 0.2
                    self.temperature[nx, ny] = self.temp_comfort

    def god_catastrophe(self, event_type: str = "heatwave"):
        """Trigger a global or large-scale event."""
        if event_type == "heatwave":
            self.temperature += np.random.uniform(8, 14)
        elif event_type == "cold_snap":
            self.temperature -= np.random.uniform(8, 14)
        elif event_type == "toxin_bloom":
            self._spawn_toxin(n=8, intensity=40)
        elif event_type == "famine":
            self.food *= 0.25
            self.stored *= 0.5
        elif event_type == "blessing":
            self._spawn_food(n=15, amount=30)
            self.toxin *= 0.5

    # ------------------------------------------------------------------
    # Observation & Stepping
    # ------------------------------------------------------------------
    def _local_stats(self, cell: Cell) -> Tuple[float, float, float, float, float, int, int]:
        x, y = cell.x, cell.y
        temp = self.temperature[x, y]
        tox = self.toxin[x, y]
        food_here = self.food[x, y] + self.stored[x, y]

        # Nearest free food direction
        food_pos = np.argwhere(self.food > 1.0)
        if len(food_pos) == 0:
            food_dx = food_dy = 0.0
        else:
            dists = np.abs(food_pos - np.array([x, y])).sum(axis=1)
            nearest = food_pos[np.argmin(dists)]
            food_dx = (nearest[0] - x) / self.grid_size
            food_dy = (nearest[1] - y) / self.grid_size

        # Nearby living cells & structures (3x3)
        n_nearby = 0
        n_struct = 0
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    if self.structure[nx, ny] > 0:
                        n_struct += 1
                    for c in self.cells:
                        if c.alive and c.x == nx and c.y == ny and c.id != cell.id:
                            n_nearby += 1
        return temp, tox, food_here, food_dx, food_dy, n_nearby, n_struct

    def _get_obs(self, cell: Cell) -> np.ndarray:
        temp, tox, food_here, food_dx, food_dy, n_nearby, n_struct = self._local_stats(cell)
        return np.array([
            cell.energy / 120.0,
            cell.health / 100.0,
            min(cell.age / 800.0, 1.5),
            (temp - self.temp_comfort) / 25.0,
            tox / 40.0,
            min(food_here / 40.0, 2.0),
            food_dx,
            food_dy,
            n_nearby / 8.0,
            n_struct / 5.0,
            cell.metabolism,
            cell.efficiency,
            cell.toxin_resist,
            cell.heat_resist,
            cell.cold_resist,
        ], dtype=np.float32)

    def _colony_stats(self) -> Dict[str, float]:
        alive = [c for c in self.cells if c.alive]
        if not alive:
            return {"biomass": 0.0, "stored": 0.0, "structures": 0.0, "avg_health": 0.0, "n_alive": 0}
        biomass = sum(c.energy + c.health for c in alive)
        stored = float(self.stored.sum())
        structures = float(self.structure.sum())
        avg_health = float(np.mean([c.health for c in alive]))
        return {
            "biomass": biomass,
            "stored": stored,
            "structures": structures,
            "avg_health": avg_health,
            "n_alive": len(alive),
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._init_world()
        # Pick a living focus agent
        alive = [i for i, c in enumerate(self.cells) if c.alive]
        self.focus_idx = alive[0] if alive else 0
        return self._get_obs(self.cells[self.focus_idx]), {}

    def step(self, action: int):
        self.steps += 1
        reward = 0.0
        terminated = False
        truncated = False
        info = {}

        # Ensure focus is alive, otherwise switch
        if not self.cells[self.focus_idx].alive:
            alive = [i for i, c in enumerate(self.cells) if c.alive]
            if not alive:
                return self._get_obs(self.cells[0]), self.r.get("death_penalty", -15.0), True, False, {"colony_extinct": True}
            self.focus_idx = alive[np.random.randint(len(alive))]

        cell = self.cells[self.focus_idx]

        # ----- Act -----
        reward += self._apply_action(cell, action)

        # ----- Environment effects on ALL cells -----
        for c in self.cells:
            if not c.alive:
                continue
            self._apply_environment(c)

        # Natural background spawns
        if np.random.rand() < self.food_spawn_rate:
            self._spawn_food(1)
        if np.random.rand() < self.toxin_spawn_rate:
            self._spawn_toxin(1)

        # Colony-level reward shaping
        stats = self._colony_stats()
        reward += stats["biomass"] * self.r.get("colony_biomass", 0.015) / 100.0
        reward += stats["stored"] * self.r.get("stored_resources", 0.025) / 50.0
        reward += stats["structures"] * self.r.get("structures", 0.04)
        reward += stats["avg_health"] * self.r.get("avg_health", 0.01) / 50.0

        # Episode end conditions
        if stats["n_alive"] == 0:
            reward += self.r.get("death_penalty", -15.0)
            terminated = True
            info["colony_extinct"] = True

        if self.steps >= self.max_steps:
            truncated = True

        info.update(stats)
        return self._get_obs(cell), float(reward), terminated, truncated, info

    def _apply_action(self, cell: Cell, action: int) -> float:
        reward = self.r.get("alive", 0.02)
        x, y = cell.x, cell.y

        if action == 1:  # N
            cell.y = max(0, cell.y - 1)
        elif action == 2:  # S
            cell.y = min(self.grid_size - 1, cell.y + 1)
        elif action == 3:  # E
            cell.x = min(self.grid_size - 1, cell.x + 1)
        elif action == 4:  # W
            cell.x = max(0, cell.x - 1)

        elif action == 5:  # Eat
            available = self.food[x, y] + self.stored[x, y]
            if available > 0:
                take = min(available, 25.0)
                # Prefer free food first
                from_free = min(self.food[x, y], take)
                self.food[x, y] -= from_free
                remaining = take - from_free
                self.stored[x, y] = max(0.0, self.stored[x, y] - remaining)
                gained = take * cell.efficiency
                cell.energy = min(160.0, cell.energy + gained)
                reward += gained * self.r.get("energy_gain", 1.2) / 25.0

        elif action == 6:  # Store food
            if self.food[x, y] > 0 and cell.energy > 5:
                amount = min(self.store_amount, self.food[x, y])
                self.food[x, y] -= amount
                self.stored[x, y] += amount
                cell.energy -= 2.0  # small cost
                reward += 0.3  # encourage storage behavior

        elif action == 7:  # Build structure
            if cell.energy >= self.build_cost and self.structure[x, y] == 0:
                cell.energy -= self.build_cost
                self.structure[x, y] = 1.0
                reward += 2.5  # strong signal for building

        elif action == 8:  # Clean toxins
            if self.toxin[x, y] > 0 and cell.energy > 8:
                cleaned = min(self.toxin[x, y], 12.0)
                self.toxin[x, y] -= cleaned
                cell.energy -= 4.0
                reward += cleaned * 0.15

        elif action == 9:  # Divide
            if cell.energy >= self.division_threshold and len([c for c in self.cells if c.alive]) < self.max_agents:
                cell.energy *= 0.42
                # Spawn child nearby
                child_x = int(np.clip(cell.x + np.random.randint(-1, 2), 0, self.grid_size - 1))
                child_y = int(np.clip(cell.y + np.random.randint(-1, 2), 0, self.grid_size - 1))
                new_id = max(c.id for c in self.cells) + 1
                child = self._spawn_cell(new_id, child_x, child_y)
                # Slight mutation
                child.metabolism = max(0.5, cell.metabolism + np.random.uniform(-0.1, 0.1))
                child.efficiency = max(0.5, cell.efficiency + np.random.uniform(-0.08, 0.08))
                child.toxin_resist = np.clip(cell.toxin_resist + np.random.uniform(-0.05, 0.08), 0.0, 1.0)
                reward += self.r.get("division_bonus", 12.0)

        return reward

    def _apply_environment(self, cell: Cell):
        x, y = cell.x, cell.y
        temp = self.temperature[x, y]
        tox = self.toxin[x, y]

        # Temperature stress
        diff = abs(temp - self.temp_comfort)
        if diff > self.temp_range:
            stress = (diff - self.temp_range) / 18.0
            resist = cell.heat_resist if temp > self.temp_comfort else cell.cold_resist
            # Structures give protection
            protection = 0.4 if self.structure[x, y] > 0 else 0.0
            damage = max(0.0, stress * 4.5 * (1.0 - resist - protection))
            cell.health -= damage

        # Toxin
        if tox > 0:
            effective = tox * (1.0 - cell.toxin_resist)
            if self.structure[x, y] > 0:
                effective *= 0.55
            cell.health -= effective * 0.12
            self.toxin[x, y] = max(0.0, tox - 1.5)  # natural decay + cleaning effect

        # Metabolism
        cell.energy -= self.base_metabolism * cell.metabolism
        cell.age += 1.0

        # Soft recovery in good conditions
        if cell.health < 100 and tox < 4 and abs(temp - self.temp_comfort) < 7:
            cell.health = min(100.0, cell.health + 0.25)

        # Death
        if cell.energy <= 0 or cell.health <= 0:
            cell.alive = False
            cell.energy = max(0.0, cell.energy)
            cell.health = max(0.0, cell.health)

        cell.energy = min(160.0, max(0.0, cell.energy))
        cell.health = min(100.0, max(0.0, cell.health))

    def render(self):
        if self.render_mode == "human":
            stats = self._colony_stats()
            print(
                f"Step {self.steps:4d} | Alive: {stats['n_alive']:2d} | "
                f"Biomass: {stats['biomass']:7.1f} | Stored: {stats['stored']:6.1f} | "
                f"Structures: {int(stats['structures'])}"
            )
