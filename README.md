# mazepilot

A drone flies through a maze in Gazebo. The only decision maker is a
TinyStories-sized language model (`roneneldan/TinyStories-8M`, 19.7M parameters,
12.9M of them token embeddings) fine-tuned into a typed decision model. Given a
short text description of what the drone senses, it returns a probability for
each of `north / east / south / west` from one forward pass. It never generates
text.

Everything else is ordinary code:

```
LiDAR (gpu_lidar, 360 samples)
   -> perception: free distance per compass direction -> open sides     control.py
   -> memory: visited cells, unexplored exits, way back, goal offset     explorer.py
   -> text prompt                                                        prompt.py
   -> TinyStories-8M: 4 action-token logits -> softmax                   brain.py
   -> safety layer: refuse a move into a wall LiDAR can see              control.py
   -> cell-to-cell flight (P-controller on Gazebo velocity control)      control.py
   -> live decision panel in the browser                                 panel.py, panel.html
```

## What the model learned

The training labels come from a fixed rule (`expert_policy` in `explorer.py`):
take the unexplored opening that points closest to the goal; if there is none,
go back the way you came. That is depth-first search with backtracking, the
Ariadne's-thread method, with a goal-direction preference. The prompt states
everything the rule needs, so the model learns to reproduce the rule exactly
and its probabilities are effectively one-hot.

Training data: 49,695 unique states from 3,000 grid mazes (sizes 4-10, loop
density 0 / 0.1 / 0.2). The episodes follow the expert but take a random open
direction 20% of the time, and every visited state is labelled with the
expert's choice. 2 epochs on CPU, about 32 minutes.

Results on 200 grid mazes with seeds never used in training (`runs/brain_eval.json`):

| Decision maker | Solved | Moves vs. shortest path |
|---|---|---|
| Fine-tuned TinyStories-8M | 200/200 | 1.23x |
| Expert rule | 200/200 | 1.23x |
| Wall follower | 200/200 | 1.73x |
| Random open direction | 62/200 | 7.2x |
| TinyStories-8M before fine-tuning | 1/200 | 8.7x |

Fine-tuned decisions take about 15-30 ms on CPU.

**Known limitation:** every training maze starts in the south-west corner with
the goal in the north-east, so the model has never seen a goal to the west or
south. On such a maze (test B below) it gets stuck flying back and forth
between two cells. Retraining with random start/goal corners would fix this.

## Setup

- Gazebo Sim 10 (Jetty) with its Python bindings (`gz.transport`, `gz.msgs`)
  on the system Python 3.14. The project venv must see them:
  `uv venv --system-site-packages --python /usr/bin/python3`, then `uv sync`
  (CPU PyTorch, transformers, numpy).
- The trained model is attached to the GitHub release, not stored in git:

  ```bash
  gh release download v0.1 -p brain-8m.zip && unzip brain-8m.zip -d checkpoints/
  ```

  Or retrain it: `python -m mazepilot.train_brain` (also downloads TinyStories-8M).
- The X3 drone (Open Robotics, CC BY 4.0) is in `models/x3/` with a LiDAR
  added; see `models/x3/ATTRIBUTION.md`.

## Demo: Gazebo and live decisions side by side

```bash
scripts/run.sh
```

One command: it generates the maze, starts Gazebo (output in `runs/gazebo.log`),
waits for the drone's LiDAR, flies with the model and opens the decision panel in
the browser. After landing the panel stays up; Ctrl-C ends the flight and closes
Gazebo. `SEED=<seed>`, `POLICY=expert` and `NO_BROWSER=1` work as variables, and
`scripts/run.sh worlds/generated/test_a.sdf` runs a fixed world.
The parts can still be started separately (`scripts/sim.sh`, then `scripts/fly.sh`).

Every `scripts/run.sh` (or `scripts/sim.sh`) run without arguments generates a new maze: a random seed
(100000-999999, outside the training, validation and test seeds), size 5-9 x 5-9
and loop density 0-0.3, all derived from the seed. Start is the south-west
corner, goal the north-east corner, the setup the model was trained on. The seed
is printed; `SEED=<seed> scripts/run.sh` builds the same maze again. The world
is written to `worlds/generated/maze.sdf` / `.json`, which `scripts/fly.sh` flies
by default. On 30 such mazes (grid check) the model solved 30/30 at 1.26x the
shortest path.

A fixed world instead:

```bash
# test maze A: 8x7, seed 424242, loop density 0.3 (none of these were in training)
python -m mazepilot.world --width 8 --height 7 --seed 424242 --loops 0.3 --out worlds/generated/test_a.sdf
scripts/run.sh worlds/generated/test_a.sdf
```

Open http://127.0.0.1:8770/ next to the Gazebo window. For every move the panel
shows the prompt the model reads, the four probabilities, the chosen direction,
the decision time, a map of what has been explored, and the move history. It
replays earlier events, so it can be opened mid-flight. `POLICY=expert
scripts/fly.sh ...` flies the rule instead of the model. Each flight is logged to
`runs/<time>-<policy>.jsonl`.

Test B (start north-east, goal south-west, the failure case above):

```bash
python -m mazepilot.world --width 7 --height 7 --seed 31337 --loops 0.15 --start 6,6 --goal 0,0 --out worlds/generated/test_b.sdf
```

## Other commands

```bash
python -m mazepilot.train_brain               # train + evaluate (writes checkpoints/brain-8m, runs/brain_eval.json)
python -m mazepilot.train_brain --eval-only
python -m mazepilot.stress                    # unseen loop density, 14x14, moved start/goal
python -m pytest
```

## Machine-specific notes

- `GZ_IP=127.0.0.1` is required on the development machine (the scripts set
  it). Without it gz-transport discovery picks another interface (wlan0,
  tailscale, docker bridges) and the GUI, the server and Python never find each
  other.
- Ogre2 renders through GLX. On the development machine the
  `/tmp/.X11-unix/X1` socket file was replaced by a dead one while Xwayland kept
  running, so every Gazebo start failed with "Couldn't open X display".
  `scripts/sim.sh` then falls back to `DISPLAY=/tmp/.X11-unix/X1_`, which
  Xwayland also listens on.
- `scripts/sim.sh` renders on the NVIDIA GPU via PRIME offload (`GPU=0` uses Mesa).
