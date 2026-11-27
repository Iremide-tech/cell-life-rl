# Cell Life RL

**Player = God. Cells = Emerging intelligence.**

This is the machine learning companion for a Godot cellular civilization game.

You (the player) act as a god: you control resources, environment conditions, disasters, and blessings.
The cells are autonomous learning agents. They must figure out how to use whatever you give them to survive, improve their world, cooperate, specialize, and eventually create civilization-level complexity.

Nothing important is hardcoded. The intelligence has to emerge.

## Core Fantasy

- Player drops resources, changes temperature, introduces toxins, creates safe zones, triggers catastrophes.
- Cells learn to gather, store, build shelters, clean toxins, signal each other, specialize, and create lasting systems.
- Success is measured at the **colony** level, not just individual survival.

## Current Features (v0.2)

- Multi-agent environment (multiple cells sharing one world)
- Cells can:
  - Move and eat
  - Store food in the environment
  - Build simple structures (shelters / storage)
  - Clean local toxins
  - Attempt division
- External **God Interface** — the training loop (or later the Godot game) can inject resource drops, temperature shifts, toxin events, etc. at any time
- Reward structure focused on colony flourishing (total biomass, stored resources, structures, average health/lifespan)
- Still uses independent PPO (easy to train and debug). Ready to evolve toward multi-agent algorithms later.

## Project Structure

```
cell-life-rl/
├── env/
│   ├── cell_env.py          # Multi-agent world + God interface
│   └── __init__.py
├── agents/
│   └── train_ppo.py         # Training script (independent PPO)
├── config/
│   └── default.yaml
├── models/
├── logs/
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/Iremide-tech/cell-life-rl.git
cd cell-life-rl
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train
python agents/train_ppo.py
```

## God Interface (how the player influences the world)

The environment exposes methods the Godot side (or the training curriculum) can call:

```python
env.god_drop_food(amount=50, x=None, y=None)      # drop food at location or random
env.god_set_temperature(global_temp=18.0)         # change world temperature
env.god_spawn_toxin(intensity=40, radius=3)       # create a toxic zone
env.god_create_safe_zone(x, y, radius=4)          # lower toxins + stable temp
env.god_catastrophe(type="heatwave" | "toxin_bloom" | "famine")
```

During training we can schedule different “divine regimes” so the cells learn to be robust under both kind and harsh gods.

## Roadmap

- [x] Multi-agent world
- [x] Environment modification (store, build, clean)
- [x] God action interface
- [ ] Shared / multi-agent policy algorithms (MAPPO, QMIX, etc.)
- [ ] Communication channel between cells
- [ ] Trait evolution + cultural learning
- [ ] ONNX export for Godot
- [ ] Curriculum of increasing god difficulty

---

You build the Godot god-game.  
This repo makes the cells worthy of worship (or capable of surviving your wrath).
