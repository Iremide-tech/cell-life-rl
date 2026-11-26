# Cell Life RL

Reinforcement Learning agents for autonomous cell survival and evolution.

This is the **ML companion** for the Godot cellular life simulation.
You focus on the game (Godot). This repo handles training intelligent cells that can later be integrated back into the game.

## Goal

Train cells that learn to:
- Seek food efficiently
- Avoid toxins and extreme environments
- Manage energy and health
- Survive as long as possible
- (Later) Reproduce and pass on useful behaviors

## Tech Stack

- **Python 3.10+**
- **Gymnasium** – environment interface
- **Stable-Baselines3** – PPO (and easy to swap to other algos)
- **PyTorch** (backend)
- Optional: ONNX export for future Godot integration

## Project Structure

```
cell-life-rl/
├── env/
│   └── cell_env.py          # Gymnasium environment (the "physics" of the cell world)
├── agents/
│   └── train_ppo.py         # Training script
├── config/
│   └── default.yaml         # Hyperparameters & env settings
├── models/                  # Saved models go here
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Clone
git clone https://github.com/Iremide-tech/cell-life-rl.git
cd cell-life-rl

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train a PPO agent
python agents/train_ppo.py
```

Training will save checkpoints in `models/`.

## Environment Overview

The `CellEnv` simulates a simplified single-cell world:

**Observation (normalized):**
- Energy, Health, Age
- Local temperature, toxin level, food density
- Distance/direction to nearest food
- Current traits (metabolism, efficiency, resistances)

**Actions (Discrete for simplicity):**
0. Stay / Wait
1. Move North
2. Move South
3. Move East
4. Move West
5. Attempt to Eat (if food is close)
6. Attempt Division (if energy high enough)

**Reward design:**
- Small positive for staying alive
- Bonus for gaining energy from food
- Penalty for taking damage / high toxin / extreme temp
- Large bonus for successful division
- Death = episode end (negative terminal reward)

This is intentionally simple so it trains fast and matches what you’ll build in Godot first.

## Next Steps (when you’re ready)

1. Make the Godot cell stats & environment match this Python env closely.
2. Export trained policy (ONNX or simple weight dump).
3. Call the policy from Godot (via GDExtension, HTTP, or rule approximation first).
4. Add multi-cell / population training later.

## Notes

- Start with discrete actions + PPO. It’s stable and easy to debug.
- Once the basic agent works, we can move to continuous actions or hierarchical RL.
- Mutation / evolution of traits can be handled outside the RL loop at first (classic evolutionary algorithms), then combined later.

---

Built for the cellular life project.  
You handle the Godot side — this side makes the cells smart.
