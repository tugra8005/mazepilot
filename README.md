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
   -> live decision panel in the browser                                 observers.py, panel.py, panel.html
```

`flight.py` runs this loop. The module, class and sequence diagrams are in
[docs/architecture.md](docs/architecture.md).

## Team and roles

Our group has four projects for this course and split them between us:

| Project | Who | Where |
|---|---|---|
| **Maze drone** | Alparslan Tuğra Şahin | this repository |
| Wrestling robot in Webots | Alparslan Tuğra Şahin | [webots-wrestling-bulldozer](https://github.com/tugra8005/webots-wrestling-bulldozer) |
| LED that blinks when you say a number out loud | Abdülbaki Bayır and Seyyid Abdulbaki Bozkurt | embedded hardware, still to be built by hand; no repository yet |
| NDN mesh network | Abdülbaki Bayır and Seyyid Abdulbaki Bozkurt | embedded hardware, still to be built by hand; no repository yet |

## The decision model experiment

**Question:** can a tiny language model that was trained only to write children's
stories become the drone's decision maker, if it answers a typed question instead of
writing text?

### How it works

1. **Typed question.** Code turns what the drone senses into a short English prompt.
   The question always has the same four possible answers: north, east, south, west.
2. **Typed answer.** The model runs once over the prompt. Only the scores of the four
   direction words as the next token are read, and softmax turns them into
   probabilities. No text is generated, so there is nothing to parse and every answer
   is valid.
3. **Fine-tuning.** All 19.7M weights are trained with cross-entropy on those four
   scores. The labels come from an expert rule (`expert_policy` in `policies.py`): take
   the unexplored opening that points closest to the goal; if there is none, go back
   the way you came. That is depth-first search with backtracking.

A real example (maze seed 140496, second move):

> A small drone is in a maze. The goal is 5 steps east and 1 step south. To the north
> the path is new. To the east there is a wall. To the south is the way back. To the
> west there is a wall. The drone has been here 1 time. The drone flies

Answer: **north 1.00**, east 0.00, south 0.00, west 0.00.

| Who does what | |
|---|---|
| **Language model** | Chooses every move from the text prompt |
| **Code** | Reads the LiDAR, remembers visited cells, writes the prompt, refuses moves into walls, flies the drone |

### Training data

243,544 different states from 6,000 generated mazes (sizes 4-10, loop density 0 / 0.1 /
0.2). Half of the mazes start and end in two random corners, the other half in any two
cells. The drone follows the expert but takes a random open direction 20% of the time,
so the data also covers unusual positions. Every state is labelled with the expert's
choice.

Training, validation and test mazes use separate seeds. On top of that, a fixed tenth
of all prompts is kept out of training and scored separately.

Training ran in two rounds: from TinyStories-8M to v0.1 on 49,695 states with the goal
to the north-east, then from v0.1 to v0.2 on the data above.

### Result 1: the typed answer alone is not enough, fine-tuning makes the difference

The same 200 test mazes and the same way of reading the answer, before and after
training. "Walls hidden" means that directions with a wall are removed from the
choices.

| Model | Walls hidden | Walls not hidden |
|---|---|---|
| TinyStories-8M before fine-tuning | 1/200 solved | 0/200 solved |
| Fine-tuned | 200/200 solved | 200/200 solved, no wall hits |

Before fine-tuning the model picked a wall in 51% of single decisions and agreed with
the expert in 22%. After fine-tuning it avoids walls from the text alone. (First
row: `tinystories_base_zero_shot` in `results/brain_eval_round1.json`, measured in the
first training round. Second row: `closed_loop_sw_ne` in `results/brain_eval.json`.)

### Result 2: it solves every kind of test maze

Grid mazes with seeds kept out of training, 200 per row, 1,400 in total
(`results/stress.json`):

| Start and goal | Solved |
|---|---|
| Two random corners | 200/200 |
| Any two cells | 200/200 |
| North-east to south-west | 200/200 |
| South-west to north-east, more loops than in training | 200/200 |
| Mazes `scripts/run.sh` generates (random corners) | 200/200 |
| 14x14, south-west to north-east | 200/200 |
| 14x14, two random corners | 200/200 |

### Result 3: compared with other decision makers

200 mazes with random start and goal (`results/brain_eval.json`):

| Decision maker | Solved | Moves vs. shortest path |
|---|---|---|
| Fine-tuned TinyStories-8M | 200/200 | 1.30x |
| Expert rule | 200/200 | 1.30x |
| Wall follower | 185/200 | 2.05x |
| Lookup table of the training data | 118/200 | 3.01x |
| Random open direction | 91/200 | 7.30x |

The lookup table returns the trained answer if the exact prompt was in the training
data, and a random open side otherwise. It shows what memorising alone would achieve.

### In Gazebo

On the maze from the example above (6x6, seed 140496, start south-west, goal
south-east) the model flew the drone to the goal in 11 moves, the shortest possible
route, in 44 seconds, with no refused moves and no LiDAR misreadings.
`SEED=140496 scripts/run.sh` flies it again.

### What the experiment shows

- **The decisions are learned, not hard-coded.** The same model with the same
  interface goes from 1 to 200 solved mazes through fine-tuning.
- **It generalises.** It agrees with the expert on 99.97% of the 2,871 validation
  prompts kept out of training, and solves 100% of the mazes where the lookup table
  solves 59%. In 14x14 mazes the goal can be 13 cells away on each axis, in training at
  most 9, and it solves all of them.
- **It is fast enough to fly with.** A decision takes about 8 ms on a 4-core server
  CPU, without a GPU.

To repeat it, see "Setup" and "Other commands".

## Setup

- Gazebo Sim 10 (Jetty) with its Python bindings (`gz.transport`, `gz.msgs`)
  on the system Python 3.14. The project venv must see them:
  `uv venv --system-site-packages --python /usr/bin/python3`, then `uv sync`
  (CPU PyTorch, transformers, numpy).
- The trained model is attached to the GitHub release, not stored in git:

  ```bash
  gh release download v0.2 -p brain-8m.zip && unzip brain-8m.zip -d checkpoints/
  ```

  Or retrain it: `python -m mazepilot.train_brain` starts from TinyStories-8M
  (downloaded). The released v0.2 model was continued from v0.1, one epoch,
  52 minutes on 4 CPU cores:
  `python -m mazepilot.train_brain --init checkpoints/brain-8m-v0.1 --epochs 1 --lr 3e-4`
  (with the v0.1 release unpacked and renamed to that folder).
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
(100000-999999, outside the training, validation and test seeds), size 5-9 x 5-9,
loop density 0-0.3, and start and goal in two random corners, all derived from the
seed. The seed is printed; `SEED=<seed> scripts/run.sh` builds the same maze again
(seeds from before v0.2 give a different maze now). The world is written to
`worlds/generated/maze.sdf` / `.json`, which `scripts/fly.sh` flies by default.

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

Test maze B (start north-east, goal south-west):

```bash
python -m mazepilot.world --width 7 --height 7 --seed 31337 --loops 0.15 --start 6,6 --goal 0,0 --out worlds/generated/test_b.sdf
```

## Other commands

```bash
python -m mazepilot.train_brain               # train + evaluate (writes checkpoints/brain-8m, results/brain_eval.json)
python -m mazepilot.train_brain --eval-only --skip-base   # without the untrained model
python -m mazepilot.stress                    # unseen loop density, 14x14, other starts/goals (writes results/stress.json)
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
