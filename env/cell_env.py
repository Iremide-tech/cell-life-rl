"""
CellEnv – Gymnasium environment for training autonomous cells.

This environment is intentionally simplified so it trains quickly
and can be mirrored closely in Godot.
"""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any


class CellEnv(gym.Env):
    """
    Single-cell survival environment.

    Observation (Box):
        [energy, health, age,
         temp, toxin, food_density,
         food_dx, food_dy,
         metabolism, efficiency, toxin_resist, heat_resist, cold_resist]

    Actions (Discrete):
        0 Stay
        1 Move N
        2 Move S
        3 Move E
        4 Move W
        5 Eat
        6 Divide
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, config: Optional[Dict[str, Any]] = None, render_mode: Optional[str] = None):
        super().__init__()

        self.config = config or {}
        env_cfg = self.config.get("env", {})

        self.grid_size = env_cfg.get("grid_size", 20)
        self.max_steps = env_cfg.get("max_steps", 1000)
        self.initial_energy = env_cfg.get("initial_energy", 100.0)
        self.initial_health = env_cfg.get("initial_health", 100.0)
        self.food_spawn_rate = env_cfg.get("food_spawn_rate", 0.08)
        self.toxin_spawn_rate = env_cfg.get("toxin_spawn_rate", 0.03)
        self.base_metabolism = env_cfg.get("base_metabolism", 0.4)
        self.division_threshold = env_cfg.get("division_energy_threshold", 85.0)
        self.temp_comfort = env_cfg.get("temperature_comfort", 25.0)
        self.temp_range = env_cfg.get("temperature_range", 15.0)

        reward_cfg = self.config.get("reward", {})
        self.r_alive = reward_cfg.get("alive", 0.05)
        self.r_energy_gain = reward_cfg.get("energy_gain", 1.5)
        self.r_damage = reward_cfg.get("damage", -2.0)
        self.r_toxin = reward_cfg.get("toxin_penalty", -1.0)
        self.r_temp = reward_cfg.get("temp_penalty", -0.8)
        self.r_division = reward_cfg.get("division_bonus", 25.0)
        self.r_death = reward_cfg.get("death_penalty", -30.0)

        # Observation: 13 continuous values (normalized roughly to [-1, 1] or [0, 1])
        self.observation_space = spaces.Box(
            low=-1.0, high=2.0, shape=(13,), dtype=np.float32
        )

        # 7 discrete actions
        self.action_space = spaces.Discrete(7)

        self.render_mode = render_mode
        self._reset_state()

    def _reset_state(self):
        self.steps = 0
        self.energy = float(self.initial_energy)
        self.health = float(self.initial_health)
        self.age = 0.0

        # Simple traits (can later be mutated / evolved)
        self.metabolism = 1.0
        self.efficiency = 1.0
        self.toxin_resist = 0.0
        self.heat_resist = 0.0
        self.cold_resist = 0.0

        # Position on grid
        self.x = self.grid_size // 2
        self.y = self.grid_size // 2

        # World state
        self.food = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.toxin = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.temperature = np.full(
            (self.grid_size, self.grid_size),
            self.temp_comfort,
            dtype=np.float32,
        )

        # Initial food
        self._spawn_food(n=8)
        self._spawn_toxin(n=3)

        self.last_reward = 0.0
        self.divided = False

    def _spawn_food(self, n: int = 1):
        for _ in range(n):
            fx = np.random.randint(0, self.grid_size)
            fy = np.random.randint(0, self.grid_size)
            self.food[fx, fy] = np.random.uniform(15.0, 40.0)

    def _spawn_toxin(self, n: int = 1):
        for _ in range(n):
            tx = np.random.randint(0, self.grid_size)
            ty = np.random.randint(0, self.grid_size)
            self.toxin[tx, ty] = np.random.uniform(10.0, 30.0)

    def _get_local_info(self) -> Tuple[float, float, float, float, float]:
        """Return temp, toxin, food_density, food_dx, food_dy at / near cell."""
        temp = self.temperature[self.x, self.y]
        tox = self.toxin[self.x, self.y]

        # Local food density (3x3)
        x0, x1 = max(0, self.x - 1), min(self.grid_size, self.x + 2)
        y0, y1 = max(0, self.y - 1), min(self.grid_size, self.y + 2)
        food_density = float(self.food[x0:x1, y0:y1].sum())

        # Direction to nearest food
        food_positions = np.argwhere(self.food > 0)
        if len(food_positions) == 0:
            food_dx, food_dy = 0.0, 0.0
        else:
            dists = np.abs(food_positions - np.array([self.x, self.y])).sum(axis=1)
            nearest = food_positions[np.argmin(dists)]
            food_dx = float(nearest[0] - self.x) / self.grid_size
            food_dy = float(nearest[1] - self.y) / self.grid_size

        return temp, tox, food_density, food_dx, food_dy

    def _get_obs(self) -> np.ndarray:
        temp, tox, food_density, food_dx, food_dy = self._get_local_info()

        obs = np.array([
            self.energy / 100.0,
            self.health / 100.0,
            min(self.age / 500.0, 1.0),
            (temp - self.temp_comfort) / 30.0,
            tox / 50.0,
            min(food_density / 50.0, 1.0),
            food_dx,
            food_dy,
            self.metabolism,
            self.efficiency,
            self.toxin_resist,
            self.heat_resist,
            self.cold_resist,
        ], dtype=np.float32)

        return obs

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {}

    def step(self, action: int):
        self.steps += 1
        self.age += 1.0
        reward = self.r_alive
        terminated = False
        truncated = False
        info = {}

        # --- Movement ---
        if action == 1:  # N
            self.y = max(0, self.y - 1)
        elif action == 2:  # S
            self.y = min(self.grid_size - 1, self.y + 1)
        elif action == 3:  # E
            self.x = min(self.grid_size - 1, self.x + 1)
        elif action == 4:  # W
            self.x = max(0, self.x - 1)

        # --- Eat ---
        if action == 5:
            food_here = self.food[self.x, self.y]
            if food_here > 0:
                gained = food_here * self.efficiency
                self.energy = min(150.0, self.energy + gained)
                reward += gained * self.r_energy_gain / 20.0
                self.food[self.x, self.y] = 0.0

        # --- Division ---
        if action == 6 and self.energy >= self.division_threshold:
            self.energy *= 0.45  # cost of division
            reward += self.r_division
            self.divided = True
            info["divided"] = True
            # For single-agent training we just give the bonus and continue

        # --- Environment effects ---
        temp, tox, _, _, _ = self._get_local_info()

        # Temperature stress
        temp_diff = abs(temp - self.temp_comfort)
        if temp_diff > self.temp_range:
            stress = (temp_diff - self.temp_range) / 20.0
            resist = self.heat_resist if temp > self.temp_comfort else self.cold_resist
            damage = max(0.0, stress * 5.0 * (1.0 - resist))
            self.health -= damage
            reward += self.r_temp * damage

        # Toxin
        if tox > 0:
            effective_tox = tox * (1.0 - self.toxin_resist)
            self.health -= effective_tox * 0.15
            reward += self.r_toxin * (effective_tox / 20.0)
            self.toxin[self.x, self.y] = max(0.0, tox - 2.0)  # slowly clean

        # Metabolism (energy drain)
        drain = self.base_metabolism * self.metabolism
        self.energy -= drain

        # Soft health recovery if conditions are good
        if self.health < 100 and tox < 5 and abs(temp - self.temp_comfort) < 8:
            self.health = min(100.0, self.health + 0.3)

        # Death conditions
        if self.energy <= 0 or self.health <= 0:
            reward += self.r_death
            terminated = True
            info["death_reason"] = "energy" if self.energy <= 0 else "health"

        # Time limit
        if self.steps >= self.max_steps:
            truncated = True

        # Random world dynamics
        if np.random.rand() < self.food_spawn_rate:
            self._spawn_food(1)
        if np.random.rand() < self.toxin_spawn_rate:
            self._spawn_toxin(1)

        # Clamp
        self.energy = max(0.0, min(150.0, self.energy))
        self.health = max(0.0, min(100.0, self.health))

        self.last_reward = reward
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        # Simple text render for debugging
        if self.render_mode == "human":
            print(
                f"Step {self.steps:4d} | E:{self.energy:5.1f} H:{self.health:5.1f} "
                f"Pos:({self.x},{self.y}) R:{self.last_reward:6.2f}"
            )


# Register a simple ID so people can do gym.make if they want
try:
    gym.register(
        id="CellEnv-v0",
        entry_point="env.cell_env:CellEnv",
        max_episode_steps=1000,
    )
except Exception:
    pass  # already registered
