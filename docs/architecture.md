# Architecture

The diagrams are Mermaid text, so GitHub draws them and they can be edited with
the code they describe.

## Modules

Arrows point from a module or group to what it imports. The core needs neither
Gazebo nor PyTorch; a test checks that. Two imports cross the groups in another
direction: `policies.py` loads `brain.py` when the model is chosen, and
`scenarios.py` asks `world.py` for the demo maze settings.

```mermaid
flowchart TB
  subgraph entry["Command line"]
    direction LR
    fly["fly.py<br/>one Gazebo flight"]
    train["train_brain.py<br/>training"]
    stress["stress.py<br/>all scenarios"]
    world["world.py<br/>maze files"]
  end
  subgraph measure["Data and evaluation"]
    direction LR
    evaluation["evaluation.py<br/>scores"]
    dataset["dataset.py<br/>labelled states"]
    scenarios["scenarios.py<br/>test maze sets"]
  end
  subgraph edge["Edge: outside world"]
    direction LR
    control["control.py<br/>Gazebo drone"]
    observers["observers.py, panel.py<br/>terminal, log, browser"]
    brain["brain.py<br/>language model"]
    sdf["sdf.py<br/>Gazebo world text"]
  end
  subgraph core["Core: plain Python"]
    flight["flight.py<br/>flight loop, interfaces"] --> policies["policies.py<br/>decision makers"]
    episode["episode.py<br/>grid episodes"] --> policies
    policies --> explorer["explorer.py<br/>memory, observation"]
    explorer --> maze["maze.py<br/>maze, generator"]
  end
  entry --> measure
  entry --> edge
  entry --> core
  measure --> edge
  measure --> core
  edge --> core
```

## Classes: a flight

`Flight` only knows the three interfaces. In Gazebo the drone is `DroneLink`, in the
tests it is `SimulatedDrone`.

```mermaid
classDiagram
  direction TB
  class Flight {
    +plan: FlightPlan
    +explorer: Explorer
    +run() FlightSummary
  }
  class Drone {
    <<interface>>
    +state
    +current_cell() Cell
    +open_dirs() list
    +takeoff() bool
    +land()
    +fly_to_neighbour(direction) moved, reason
  }
  class Policy {
    <<interface>>
    +decide(obs) Decision
  }
  class FlightObserver {
    +on_start(plan)
    +on_takeoff(ok)
    +on_choice(choice)
    +on_drift(expected, actual)
    +on_move(move)
    +on_arrival(obs)
    +on_end(summary)
  }
  class Explorer {
    +cell: Cell
    +visits: dict
    +parent: dict
    +observe(open_dirs) Observation
    +moved(direction)
  }
  class DroneLink {
    Gazebo topics, LiDAR, controller
  }
  class SimulatedDrone {
    tests only
  }
  class ConsoleObserver
  class JsonlLog
  class PanelObserver
  class Panel {
    +publish(event)
  }
  Flight o--> Drone
  Flight o--> Policy
  Flight o--> "0..*" FlightObserver
  Flight *--> Explorer
  Drone <|.. DroneLink
  Drone <|.. SimulatedDrone
  FlightObserver <|-- ConsoleObserver
  FlightObserver <|-- JsonlLog
  FlightObserver <|-- PanelObserver
  PanelObserver ..> Panel : publish
```

## Classes: decision makers

```mermaid
classDiagram
  direction TB
  class Policy {
    <<interface>>
    +decide(obs) Decision
  }
  class BatchPolicy {
    <<interface>>
    +decide_batch(observations) list~Decision~
  }
  class Decision {
    +action: str
    +probs: dict or None
  }
  class Brain {
    +mask_walls: bool
    +with_mask(mask_walls) Brain
    +probs_batch(observations) Tensor
  }
  class RulePolicy {
    +rule: function
  }
  class LookupPolicy {
    +table: dict
    +fallback: Policy
  }
  class RandomPolicy
  class PolicyEntry {
    +label(ckpt) str
    +build(ckpt, mask_walls) Policy
  }
  Policy <|-- BatchPolicy
  BatchPolicy <|.. Brain
  Policy <|.. RulePolicy
  Policy <|.. RandomPolicy
  Policy <|.. LookupPolicy
  LookupPolicy o--> Policy : fallback
  Policy ..> Decision
  PolicyEntry ..> Policy : builds
  note for RulePolicy "wraps expert_policy or wall_follower_policy"
```

## Sequence: one flight

```mermaid
sequenceDiagram
  participant F as Flight
  participant D as Drone
  participant E as Explorer
  participant P as Policy
  participant O as Observers
  F->>O: on_start(plan)
  F->>D: takeoff()
  F->>O: on_takeoff(ok)
  loop until the goal or the step limit
    F->>D: open_dirs()
    D-->>F: open sides from the LiDAR
    F->>E: observe(open sides)
    E-->>F: Observation
    alt at the goal
      F->>O: on_arrival(obs)
    else
      F->>P: decide(obs)
      P-->>F: Decision
      F->>O: on_choice(choice)
      F->>D: fly_to_neighbour(action)
      D-->>F: moved, reason
      opt the drone is in the next cell, even if the move was aborted
        F->>E: moved(action)
      end
      F->>O: on_move(move)
    end
  end
  F->>D: land()
  F->>O: on_end(summary)
```

## Activity: one decision of the language model

```mermaid
flowchart TB
  obs["Observation"] --> prompt["prompt.py<br/>short English text"]
  prompt --> lm["TinyStories-8M<br/>one forward pass"]
  lm --> logits["scores of the 4 tokens<br/>north, east, south, west"]
  logits --> mask{"mask walls?"}
  mask -- yes --> hide["walled sides to minus infinity"] --> soft["softmax"]
  mask -- no --> soft
  soft --> dec["Decision<br/>action and probabilities"]
  dec --> safe{"LiDAR sees<br/>a wall there?"}
  safe -- yes --> refuse["refused, drone stays"]
  safe -- no --> go["fly to the next cell"]
```

## Pipeline: training and evaluation

```mermaid
flowchart TB
  seeds["maze seeds<br/>train, validation, test are disjoint"] --> collect["dataset.collect<br/>fly the expert, 20% random moves"]
  collect --> split{"held_out(prompt)?"}
  split -- "9 in 10" --> trainset["training states"]
  split -- "1 in 10, never trained on" --> unseen["unseen prompts"]
  trainset --> trainer["Trainer.fit"]
  trainer --> ckpt[("checkpoints/brain-8m")]
  ckpt --> ev["evaluation.evaluate"]
  unseen --> ev
  ckpt --> st["stress.py<br/>7 scenarios"]
  ev --> r1[("results/brain_eval.json")]
  st --> r2[("results/stress.json")]
```

## Patterns, and why they are there

| Pattern | Where | What it buys |
|---|---|---|
| Strategy | `Policy` and its implementations | Model, expert and baselines are interchangeable in flights and in grid episodes |
| Observer | `FlightObserver` | Terminal, log and panel can be added or removed without touching the flight loop |
| Adapter | `RulePolicy`, `DroneLink` | Plain functions fit the `Policy` interface; Gazebo topics fit the `Drone` interface |
| Registry with factories | `POLICIES`, `SCENARIOS` | A new decision maker or test scenario is one new entry |

How SOLID shows up:

- **Single responsibility:** flying, deciding, reporting, data, training and
  evaluation are separate modules.
- **Open/closed:** new policies, observers and scenarios are additions, not edits to
  the code that uses them.
- **Liskov substitution:** the tests run the same `Flight` with a simulated drone and
  get the same moves as the grid episode.
- **Interface segregation:** a rule only needs `decide`; `decide_batch` is asked of
  the model alone.
- **Dependency inversion:** `Flight` depends on `Drone`, `Policy` and
  `FlightObserver`; only `fly.py` picks the concrete classes.
