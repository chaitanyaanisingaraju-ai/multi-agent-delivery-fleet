> **Legacy.** This is the README of the earlier warehouse-swarm milestone, kept for reference. The project has since moved on to the warehouse delivery fleet (dynamic task allocation, coevolution and CEM-RL) described in the [main README](../README.md). The warehouse code, scripts and tests are unchanged and still run; relative links below are relative to the project root.

# Energy-Aware Multi-Agent Reinforcement Learning for Warehouse Robot Swarms

This project studies **energy-aware multi-robot navigation and coordination in a dynamic warehouse**, with autonomous charging and safe path replanning. It provides a configurable 2D warehouse, kinematic robots, deterministic task assignment, simultaneous-action conflict resolution, a grid A* baseline, battery and multi-station charging logistics, moving obstacles with replanning, a Pygame view, a headless Gymnasium single-agent environment with a Stable-Baselines3 PPO baseline, and — in Phase 7 — a **learned multi-robot navigation controller trained by Evolutionary Reinforcement Learning** (see [Phase 7](#phase-7-evolutionary-reinforcement-learning-erl)). Phase 8 adds a **live operations console**: a continuously running floor with named shelves, per-robot telemetry, and operator control over where any robot goes next (see [Phase 8](#phase-8-live-operations-console)). MAPPO is not implemented.

## Quick start (Windows): just double-click

Windows machines usually end up with more than one Python, and `py -3` picks the
newest one -- which is often *not* the one this project's packages were installed
into. That is what produces `No module named 'yaml'`, and a Python installed
without its standard tooling then also reports `No module named pip`.

You do not have to sort that out by hand. In the project folder:

| Double-click | What it does |
| --- | --- |
| **OPERATIONS_CONSOLE.bat** | The live, interactive warehouse console (start here) |
| **RUN_SIMULATION.bat** | Runs the warehouse with the trained ERL policy |
| **RUN_SIMULATION_ASTAR.bat** | Runs the same warehouse with the original A* planner |
| **TRAIN_ERL.bat** | Trains a new ERL policy from scratch |
| **FIX_ENVIRONMENT.bat** | Repairs Python and reports what it found, without running anything |

Each one finds a Python that already has the project's packages and uses that.
If none of them has, it restores `pip` (via `ensurepip`, falling back to the
official `get-pip.py`) and installs what is missing. The Microsoft Store
placeholder `python.exe` is recognised and skipped rather than run, since
executing it just opens the Store.

By default only what the simulation and ERL actually need is installed -- numpy,
pygame, PyYAML, matplotlib, pytest. `stable-baselines3` (and the multi-gigabyte
PyTorch download behind it) is skipped, because only the older single-agent PPO
milestone uses it. To include it:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1 -Task check -Full
```

`setup_and_run.ps1` also accepts `-Task erl|astar|train|evaluate|plot|test|check`
if you would rather drive it from a terminal.

## Installation

Python 3.10 or newer is required. From the project root:

```powershell
py -3 -m pip install -r requirements.txt
```

A virtual environment is recommended for a team setup:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Run the simulator

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\run_simulation.py
```

Controls: `SPACE` pauses/resumes, `R` resets the deterministic world, and `ESC` exits.

## Visual Simulation

The visual entry point is [scripts/run_simulation.py](scripts/run_simulation.py). The default YAML map is `70 x 45` cells laid out as twelve shelf racks in four columns and three rows, ten charging stations, ten robots, a `5 FPS` render clock, and a `2000`-step ceiling. Rendering is deliberately slower than simulation logic so the warehouse remains useful for demonstrations.

Launch the default demonstration:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\run_simulation.py
```

Choose the demonstration size and behavior from the command line:

```powershell
py -3 scripts\run_simulation.py --robots 15 --width 70 --height 45 --fps 5 --steps 1000 --dynamic-obstacles --seed 7
```

The renderer fits the large map into a fixed window and supports mouse-wheel zoom. Controls: `P` or `SPACE` pause/resume, `N` advance one step while paused, `R` reset, `+`/`=` increase render speed, `-` decrease render speed, and `ESC` exit. Completion pauses on the final state and displays `ALL TASKS COMPLETE`; it does not close or auto-reset.

Visual legend: brown shelves/static obstacles, blue robots with IDs, green task goals, yellow station markers, orange dynamic obstacles, gold rings for queued/charging robots, and orange rings for blocked/waiting robots. The small orange boxes in dynamic mode are moving obstacles; the brown blocks are shelves/static obstacles.

Charging stations are placed deterministically: the four corners and the centre first, then each additional station goes wherever coverage is currently worst (farthest-point sampling over the free aisle cells). With the default ten stations the mean walk to a charger from anywhere on the floor is about 11 cells and the worst case is 26. Station IDs and queue/occupancy state are shown in the map/sidebar.

## Milestone 2: Gymnasium RL Environment

`WarehouseNavigationEnv` is a single-agent environment that controls robot 0 over the existing static warehouse map. It does not create a Pygame window and can be used in notebooks, tests, or training scripts:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 -c "from warehouse_swarm.rl import WarehouseNavigationEnv; env=WarehouseNavigationEnv(); print(env.reset(seed=7)[0])"
```

The environment uses `spaces.Discrete(5)`:

- `0`: stay
- `1`: up (`y - 1`)
- `2`: down (`y + 1`)
- `3`: left (`x - 1`)
- `4`: right (`x + 1`)

The observation is an 11-value `float32` vector in `[-1, 1]`:

| Index | Meaning |
| --- | --- |
| 0-1 | Normalized robot x/y position |
| 2-3 | Normalized goal x/y position |
| 4-5 | Normalized relative goal x/y |
| 6-9 | Normalized clear distance up/down/left/right |
| 10 | Normalized episode progress |

Rewards combine a small step penalty, distance progress, invalid-action penalty, stay penalty, goal bonus, and collision penalty. Invalid moves remain at the previous valid cell and are reported in `info["invalid_action"]`. Static obstacle and boundary collisions are prevented rather than silently applied.

An episode terminates when the goal is reached or a genuine collision failure occurs. It truncates when `max_episode_steps` is reached. `reset(seed=...)` uses Gymnasium's seeded RNG, and fixed positions can be supplied through the constructor or `reset(options={"start": ..., "goal": ...})`.

Run the headless random baseline:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\evaluate_random_policy.py --episodes 10 --max-steps 200
```

## Milestone 3: Single-Agent PPO

Stable-Baselines3 PPO uses the existing 11-dimensional `WarehouseNavigationEnv` observation and the shared five-action discrete space. Training is headless and does not open Pygame:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 -m pip install -r requirements.txt
py -3 scripts\train_ppo.py --timesteps 10000 --seed 7
py -3 scripts\evaluate_ppo.py --model-path models\warehouse_ppo.zip --episodes 20
py -3 scripts\compare_baselines.py --model-path models\warehouse_ppo.zip --episodes 20
```

For a quick smoke run:

```powershell
py -3 scripts\train_ppo.py --timesteps 64 --max-episode-steps 20 --model-path models\smoke_ppo --log-path results\smoke_monitor.csv
```

Training writes a model zip and metadata JSON. Evaluation writes detailed episode rows to CSV. Generated model and result artifacts are ignored by Git. A short smoke run validates the pipeline only; it is not a meaningful performance experiment.

The comparison reports success rate, reward, steps, path length, invalid actions, and collisions. Random and PPO rewards use the environment reward; A* is a classical planner and is compared primarily on success, path length, steps, invalid movements, and collisions.

## Phase 4: Multi-Robot Coordinator

The multi-robot foundation is available through:

```python
from warehouse_swarm.multi_robot import MultiRobotCoordinator

coordinator = MultiRobotCoordinator(robot_count=10)
states, metrics = coordinator.reset(seed=7)
result = coordinator.step([0] * 10)
```

The coordinator supports 10, 15, and 20 robots by configuration, with 10 as the default. It reuses the existing `Warehouse`, `Robot`, `Task`, `RobotStatus`, and A* implementations. Each robot receives an individual valid goal and has an independent state containing its position, goal, status, previous position, action, distance, completion, blocked movements, invalid movements, and conflict counts.

Actions use the same shared mapping as the single-agent environment: `0` stay, `1` up, `2` down, `3` left, and `4` right. They may be supplied as a list/NumPy-compatible iterable with one action per robot or as a dictionary keyed by robot ID. All proposals are generated before any positions are committed.

Conflict resolution is deterministic: invalid boundary/obstacle moves are rejected; same-destination conflicts give priority to the lowest robot ID; position swaps are rejected for both robots; and moves into positions that remain occupied are rejected. The coordinator never commits overlapping positions. `assign_goal(robot_id, goal)` validates and reactivates an individual robot task.

Metrics include robot/task completion, completion rate, steps, total and average distance, invalid and blocked movements, conflicts, collisions, average distance to goals, current moving/waiting/completed counts, and whether all goals are complete. `get_astar_actions()` supplies independent A* proposals through the same safety layer.

Run a headless coordinator evaluation:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\evaluate_multi_robot.py --robots 10 --steps 100 --controller astar
py -3 scripts\evaluate_multi_robot.py --robots 10 --steps 100 --controller random
```

This phase is a simulation coordinator foundation. Battery and charging, dynamic obstacles, MAPPO, PPO multi-agent training, and the live teacher interface are intentionally not implemented. The single-agent PPO environment remains separate and unchanged.

## Phase 5: Battery and Charging

The battery-aware coordinator is available through:

```python
from warehouse_swarm.multi_robot import BatteryAwareMultiRobotCoordinator

coordinator = BatteryAwareMultiRobotCoordinator(robot_count=10)
coordinator.reset(seed=7)
coordinator.step()  # A* movement plus rule-based charging decisions
```

Default simulation parameters are `100.0` maximum/initial battery, `1.0` energy per movement, `0.0` idle energy, `5.0` energy charged per step, a low-battery threshold of `25.0`, an emergency threshold of `10.0`, `10.0` reserve energy, and an `80%` charging target. These are configurable simulation assumptions, not physical battery specifications.

Ten single-capacity charging stations are created by default, and any count is supported (`charging.station_count`). Stations are validated against warehouse bounds and static obstacles. Reservations are unique per robot, queue order is deterministic by queue length and station ID, duplicate queue entries are prevented, and a charging robot retains its station until the target is reached. Station travel uses A* proposals through the existing simultaneous conflict-resolution layer.

Robots autonomously request a station when their battery is low or their estimated task energy plus reserve exceeds the battery. Emergency robots are flagged and counted. On arrival, a robot charges to the configured target, releases the station, and resumes its original task goal. Battery and charging metrics include consumed/charged energy, battery ranges, low/emergency/seeking/queued/charging counts, sessions, wait/duration averages, utilization, and unreachable-station events.

Run the headless battery evaluation for the supported robot counts:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\evaluate\evaluate_battery.py --robots 10 --steps 100
py -3 scripts\evaluate\evaluate_battery.py --robots 15 --steps 100
py -3 scripts\evaluate\evaluate_battery.py --robots 20 --steps 100
```

Use `--initial-battery 15` to exercise the charging decision path and `--output results\battery.json` to save measured metrics. Charging decisions are currently rule-based. Dynamic obstacles, MAPPO, multi-agent PPO training, and the live interface are not implemented.

## Phase 6: Dynamic Obstacles and Safe Replanning

Dynamic obstacles are available through `DynamicObstacleCoordinator` and are disabled by default for the original simulator and Phase 1-5 behavior:

```python
from warehouse_swarm.multi_robot import DynamicObstacleCoordinator

coordinator = DynamicObstacleCoordinator(robot_count=10, dynamic_obstacles_enabled=True)
coordinator.reset(seed=7)
coordinator.step()
```

Obstacles use deterministic horizontal or vertical back-and-forth movement. Their proposals are committed atomically only when they remain inside bounds and clear of static shelves, robots, stations, and other dynamic obstacles. Planning includes active dynamic obstacle cells. When an old route's next cell becomes blocked, the coordinator records an invalidation and replans with A* while preserving the task or charging destination. Failed replans wait safely and record a diagnostic; no robot is teleported or moved outside the existing conflict resolver.

The dynamic step order is: propose/commit obstacle moves, compare old routes with dynamic-aware routes, generate safe robot actions, run the existing simultaneous conflict resolver, apply battery updates, process charging arrivals/sessions, and update metrics. Dynamic metrics include obstacle movement/block counts, path invalidations, replan attempts/successes/failures, obstacle-blocked steps, replan averages, waiting, and tasks completed after replanning.

Run the headless dynamic evaluations:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\evaluate\evaluate_dynamic_obstacles.py --robots 10
py -3 scripts\evaluate\evaluate_dynamic_obstacles.py --robots 15
py -3 scripts\evaluate\evaluate_dynamic_obstacles.py --robots 20
```

Dynamic obstacle movement and replanning are deterministic for a fixed seed. Current limitations are simple grid patterns, no dynamic-obstacle learning policy, and no MAPPO or live interface.

### Phase 5.1 Evaluation Modes

The evaluator has two explicit modes:

- `stress`: 15 initial battery, 100 steps. This intentionally demonstrates emergency behavior, energy-infeasible station routes, and congestion.
- `operational`: 80 initial battery, 500 steps. This measures normal task completion and charging utilization with a realistic reserve.

Diagnostics distinguish `insufficient_energy`, `no_reachable_station`, queue/reservation state, and conflict starvation. Station requests are throttled after an infeasible decision, and A* proposals plan around current robot occupancy. Conflict priority ages waiting robots rather than always favoring one ID. These are stabilization mechanisms, not guarantees of optimal multi-robot traffic.

Run the Gymnasium checker:

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 -c "from gymnasium.utils.env_checker import check_env; from warehouse_swarm.rl import WarehouseNavigationEnv; check_env(WarehouseNavigationEnv(), skip_render_check=True); print('checker=ok')"
```

## Phase 8: Live Operations Console

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\run_live.py
py -3 scripts\run_live.py --robots 20 --tick-rate 6 --controller astar
```

A continuously running warehouse rather than a fixed episode. It ends when you close it.

### What is on screen

Every location is named, so a job can be stated out loud. The twelve shelf racks are **A1-A4** across the top, **B1-B4** through the middle and **C1-C4** along the bottom; three **dispatch bays D1-D3** line the right-hand wall; the ten charging stations are **CS1-CS10**, each showing its queue length. Robots are **R1-Rn**, each with a fixed colour, a battery tick under it, and a ring that says what it is doing -- gold for charging, amber for queued, red for a critical battery.

- **Top bar**: jobs completed, throughput per simulated minute, average battery, how many robots are charging, queued, stranded, and how many rescues have been needed.
- **Warehouse floor**: shelving drawn with depth, planned routes (bright for the selected robot, faint for everyone else), destination markers flagged with the location name.
- **Fleet dock**: one chip per robot with battery, a status dot and its current destination. Wraps to two rows past a dozen robots. Click a chip to select that robot.
- **Inspector**: the robot picker dropdown, then live telemetry -- battery, current job, position and destination, distance travelled, jobs completed, average job time, energy used, charging sessions, rescues, conflicts, and what share of its ticks it has spent moving rather than waiting.
- **Activity log**: picks, deliveries, charging, redirects and rescues as they happen.

### Redirecting a robot

Pick a robot, choose a destination, press **Send** -- or simply **right-click any shelf or bay** to send the selected robot straight there.

Nothing about this is a special case in the simulation. The robot's goal changes, it replans from wherever it currently stands, and every other robot meets the new traffic through the same observations and the same conflict resolver on the very next tick. Watch the faint route lines when you redirect a robot across a busy aisle: the robots it now cuts across visibly re-route around it.

### Controls

| | |
| --- | --- |
| Click a robot or a fleet chip | Select it |
| Right-click a shelf or bay | Send the selected robot there |
| `SPACE` / `P` | Pause and resume |
| `+` / `-` | Simulation speed (1-30 ticks per second) |
| `TAB` / `1`-`9` | Next robot / select robot by number |
| `R`, `L` | Toggle routes, toggle labels |
| `ESC` / `Q` / close window | Quit |

Rendering runs at 60 fps regardless of the tick rate, and robots are drawn interpolated between ticks, so slowing the simulation down gives you smooth motion rather than a slideshow.

### Three defects this phase exposed

A simulation that runs for hours puts weight on the charging logistics that a 400-step episode never does. Three failures showed up, all of which ended with the floor seizing up:

1. **Robots waited too long to charge.** A station was only requested once the battery fell to the low threshold, by which point the nearest station was often further away than the remaining charge -- the request was refused as infeasible, permanently, and the robot worked until it was flat. Robots now leave for a charger while the trip is still affordable, based on the distance to the nearest station rather than a fixed battery level.
2. **Queued robots froze wherever they stood.** A robot waiting its turn held position, often mid-aisle, where it became a permanent obstacle. Queued robots now move to a staging position near their station and wait there.
3. **A stuck robot held its station forever.** One robot that reserved a station and then could not reach it blocked that station and everyone queued behind it indefinitely. Reservations now expire if they go unused.

A fourth change makes the energy model mean something: **a robot with an empty battery no longer moves.** Movement cost had been clamped to whatever charge remained, so a robot at 0% kept working forever and energy-aware planning was decorative. A flat robot now stops -- and because a stopped robot in an aisle is a wall, not merely an idle robot, the console models what a real warehouse does and sends a **mobile power unit** after a short delay. Every rescue is logged and counted in the top bar, so the cost of poor charging decisions stays visible rather than being quietly absorbed.

Measured effect at 12 robots over 1500 ticks: before, the floor stalled at 33 jobs with three dead robots blocking arteries and the rest idle 85% of the time; after, it sustains roughly 35 jobs per simulated minute indefinitely.

### Endurance and provisioning

A robot carries 100 units and spends 0.4 per cell, so a charge covers about 150 cells of travel. Against an average job of roughly 40 cells that works out at **three jobs per charge** (measured over 2000 ticks: 3.05 jobs per charge with 12 robots, 2.77 with 20, median 3 in both). Stations are provisioned at ten for up to twenty robots -- comfortably above half the fleet, which is what keeps the queue short.

The earlier configuration made this obvious by getting it wrong: at 1.0 units per cell with five stations, a robot ran flat part-way through its *first* job, the queues backed up, and the floor needed a dozen power-unit rescues every few hundred ticks. With the current numbers, a 2000-tick run at 12 robots needs **zero** rescues and strands nobody.

## Phase 7: Evolutionary Reinforcement Learning (ERL)

Phase 7 replaces the hand-written A* navigation controller with a **learned** one, trained by Evolutionary Reinforcement Learning: a genetic algorithm over policy networks, hybridised with a gradient-based Double DQN learner that trains on the transitions the population generates. It follows Khadka and Tumer's ERL, adapted to the multi-robot warehouse.

Everything is NumPy only. No PyTorch, TensorFlow, or GPU is required, and nothing new has to be installed beyond the existing `requirements.txt`.

### Why ERL here

The evolutionary half and the gradient half fail in opposite ways, and each covers the other's weakness:

| | Genetic algorithm alone | Double DQN alone | ERL (both) |
| --- | --- | --- | --- |
| Handles sparse, delayed team reward | yes | poorly | yes |
| Uses every collected transition | no, discards all per-step data | yes | yes |
| Explores by | mutating whole policies | epsilon-greedy jitter | both |
| Parallelises | trivially, one process per individual | not really | yes |

Evolution supplies diverse behaviour and a fitness signal that tolerates a reward arriving hundreds of steps after the decision that earned it. The learner extracts far more per collected step than mutation can. The two are connected by one channel: the learner's network is periodically **injected** into the population, where selection decides whether gradient information was actually useful. A bad injection is simply bred out.

### What the policy controls

One shared network controls **task navigation** for every robot: the same five actions the rest of the project uses (`stay`, `up`, `down`, `left`, `right`). Sharing a single policy across robots is what lets a network trained with 10 robots run a 20-robot warehouse unchanged.

Everything else is deliberately left as-is, so results are attributable to the policy rather than to a rewritten simulator:

- the deterministic simultaneous-action conflict resolver still vetoes every unsafe move,
- the battery model, station reservations, and queueing still run rule-based,
- dynamic obstacles and replanning are unchanged.

A robot that is charging or travelling to a station is under rule-based control; its actions are excluded from the learner's replay buffer so the policy is never credited or blamed for a decision it did not make.

Energy awareness enters through the reward rather than through extra actions: every unit of battery spent moving is charged against the policy, and a robot's first drop into the emergency band costs it outright.

### Training speed: distance fields instead of per-step A*

Population-based training needs thousands of episodes, and profiling showed the original step was spending **95% of its time inside A*** -- about 17 searches per step, mostly to answer "how far is this robot from its goal?" for the charging rules.

Phase 7 answers that question with breadth-first **distance fields**: one sweep per goal and per station when the warehouse is reset, then O(1) lookups for the rest of the episode. That removes the per-step, per-robot goal-distance search entirely -- and note the original answered it *without* regard to robot occupancy too, so the field returns exactly the same number.

Station routing is a different matter and is deliberately left as exact A*: choosing and walking to a station has to account for the robots in the way, and it happens rarely enough that it is not worth approximating. Field-based station routing was measured and rejected -- it cost 3.4 points of completion at 20 robots, because greedy descent cannot detour around another robot.

`FastPlanningCoordinator` therefore keeps every simulation rule identical, and `tests/test_erl.py` asserts step-for-step agreement with the original coordinator at 10, 15, and 20 robots -- positions, batteries, completion, energy, and invalid moves all match exactly.

Measured on the default map, per simulation step:

| Controller supplying actions | Original | With distance fields |
| --- | --- | --- |
| A* baseline, 10 robots | ~22 ms | ~13 ms |
| Random actions, 10 robots (early training) | ~22 ms | ~6 ms |
| Trained policy, 10 robots | ~22 ms | ~2 ms |

The speed-up grows as the policy improves, because a competent policy strands fewer robots and so triggers far fewer station searches. A 400-step training episode drops from roughly nine seconds to under one, which is what turns a multi-day population search into a twenty-minute one.

The fields also pay for themselves a second time: their local gradient becomes an observation feature, so the policy starts from "which neighbouring cell is closer to my goal" and spends its capacity learning *when to deviate* -- for congestion, for energy -- rather than rediscovering pathfinding.

### Observation and reward

Each robot sees the same 30-value vector, normalised to `[-1, 1]` and independent of map size and robot count:

| Index | Meaning |
| --- | --- |
| 0-1 | Normalised position |
| 2-3 | Normalised offset to goal |
| 4-5 | Straight-line and shortest-route distance to goal |
| 6-10 | Battery level, low/emergency flags, charging and seeking-charge flags |
| 11-14 | Static obstacle or wall in each of the four directions |
| 15-18 | Another robot in each of the four directions |
| 19-22 | Route-distance gradient in each of the four directions |
| 23-25 | Offset and distance to the nearest robot |
| 26 | Local congestion (robots within two cells) |
| 27 | Distance to the nearest charging station |
| 28-29 | Episode progress, completion flag |

The reward combines shortest-route progress, a step penalty, penalties for invalid and conflict-rejected moves, a goal bonus, a per-unit energy charge, and a one-off emergency-battery penalty. Episode **fitness** -- the scalar the genetic algorithm ranks -- is the mean per-robot return plus a completion bonus and a small time penalty, so two policies that both finish every task are still separated by how fast they did it.

### Train

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 scripts\train_erl.py
```

The defaults in [configs/erl_config.yaml](configs/erl_config.yaml) run 15 robots, 400-step episodes, a population of 16, and 150 generations, which takes roughly 20-40 minutes on a laptop depending on core count. Every setting can be overridden from the command line:

```powershell
py -3 scripts\train_erl.py --robots 20 --generations 300 --population 24 --workers 6
py -3 scripts\train_erl.py --dynamic-obstacles --battery 40
py -3 scripts\train_erl.py --generations 5 --population 6 --steps 150 --workers 1   # smoke run
```

The population is evaluated **in parallel**, one process per individual, using the `spawn` start method so the same code path runs on Windows and Linux. `--workers 0` (the default) picks CPU cores minus one, capped at the population size; `--workers 1` runs serially, which is easier to debug and profile.

Training writes a champion policy to `models\warehouse_erl.npz` plus a metadata JSON, and a per-generation log to `results\erl_training_log.csv`. It checkpoints every ten generations and saves on `Ctrl+C`, so an interrupted run is not a lost run.

Every generation evaluates the whole population on the **same** episode (common random numbers), so fitness differences reflect the policies rather than the luck of the draw, and the episode seed advances each generation so a policy cannot memorise one layout. The champion is only promoted after re-running on held-out seeds it never trained on.

### The ablation: ERL against evolution alone

`--mode ea` disables the gradient learner and injection, leaving pure neuroevolution with an identical budget. This is the comparison worth putting in a report -- it isolates what the RL half actually contributes:

```powershell
py -3 scripts\train_erl.py --mode erl --model-path models\warehouse_erl --log-name erl_training_log.csv
py -3 scripts\train_erl.py --mode ea  --model-path models\warehouse_ea  --log-name ea_training_log.csv
py -3 scripts\plot_erl.py --compare results\ea_training_log.csv
```

`--mode ea` needs no learner and is a little faster per generation, but is markedly less sample-efficient per generation -- which is the point of the experiment.

### Evaluate

```powershell
py -3 scripts\evaluate_erl.py --model-path models\warehouse_erl.npz --robots 10 15 20 --episodes 10
```

The learned policy, A*, a greedy field-following planner, and a random controller are all run on the **same** held-out seeds. The table reports completion rate, steps, energy consumed, **energy per completed task**, conflicts, invalid moves, charging sessions, emergency events, and stranded robots, and is written to `results\erl_evaluation_summary.csv` alongside the per-episode rows.

### Results

A reference run of the shipped defaults -- 15 robots, 400-step episodes, population 16, 150 generations, about 15 minutes on two cores -- evaluated on 6 held-out seeds per robot count. Every controller saw the same seeds, and the ERL and EA policies were trained **only at 15 robots**:

**Tasks completed**

| Robots | ERL | Evolution only | A* | Greedy | Random |
| --- | --- | --- | --- | --- | --- |
| 10 | **100.0%** | 88.3% | 96.7% | 71.7% | 3.3% |
| 15 *(trained)* | 97.8% | 86.7% | **100.0%** | 67.8% | 8.9% |
| 20 | 96.7% | 78.3% | **100.0%** | 65.0% | 7.5% |

**Energy per completed task** (lower is better)

| Robots | ERL | A* | Greedy |
| --- | --- | --- | --- |
| 10 | **16.9** | 19.6 | 18.3 |
| 15 | **16.3** | 16.8 | 16.6 |
| 20 | 18.1 | **17.5** | 18.2 |

**Movement conflicts per episode** (lower is better)

| Robots | ERL | Evolution only | A* | Greedy |
| --- | --- | --- | --- | --- |
| 10 | 5.5 | 323.0 | **1.0** | 619.7 |
| 15 | 19.0 | 505.5 | **1.3** | 1544.3 |
| 20 | 31.7 | 1132.3 | **3.2** | 2233.2 |

What this supports, and what it does not:

- **The learned policy is competitive with the classical planner, and beats it on the size it was tuned around.** At 10 robots ERL finishes every task in 103 steps against A*'s 145, and it does so on less energy per task. At 15 and 20 robots A* edges ahead on completion. ERL is decisively better than the greedy planner it could have collapsed into (68% -> 98% at 15 robots) and than random (9%).
- **ERL is the more energy-efficient controller at 10 and 15 robots**, which is the metric this project is actually about. A* wins on raw completion by being relentless; the learned policy gets a comparable amount of work done for fewer battery units.
- **The hybrid is what does the work.** At an identical budget, evolution alone reaches 86.7% where ERL reaches 97.8%, and the gap widens with robot count -- 78.3% against 96.7% at 20 robots. The conflict counts say why: the EA-only policy causes seventeen to thirty-five times as many rejected moves.
- **It generalises across swarm size.** A policy trained with 15 robots runs 10 and 20 without retraining, because the observation is per-robot, local and normalised.
- **A\* still wins on traffic.** Its per-step search coordinates around occupancy almost perfectly (one to three conflicts per episode) and it finishes in fewer steps at higher densities. ERL keeps congestion two orders of magnitude below greedy but has not learned A*'s clean yielding, and it still makes some invalid moves in the densest cases.

A policy is tied to the floor plan it learned. When the warehouse was rebuilt from eight racks to twelve, the old policy still transferred -- it beat greedy everywhere -- but its invalid-move count jumped from near zero to around 200 per episode, because it was steering by a shelf layout that no longer existed. Retraining on the new map (15 minutes) removed that. **Retrain after changing the map**; `scripts\train_erl.py` reads `configs\default_config.yaml`, so no other change is needed.

Per-generation fitness is noisy because the episode seed changes every generation and warehouse layouts differ sharply in difficulty; the champion curve, measured on fixed held-out seeds, is the one that shows the trend (roughly 40 -> 52 over 150 generations).

### Plot

```powershell
py -3 scripts\plot_erl.py
```

Writes `results\erl_training_curves.png` (fitness, completion rate, energy, and learner loss per generation) and `results\erl_controller_comparison.png` (completion and energy efficiency per controller and robot count). The CSVs remain the authoritative numbers.

### Watch the learned policy drive the warehouse

The visualisation is unchanged -- the same map, colours, legend and controls. Only the source of the robots' movement decisions differs, and the sidebar names the active controller:

```powershell
py -3 scripts\run_simulation.py --controller erl --model models\warehouse_erl.npz
py -3 scripts\run_simulation.py --controller astar                                  # the original baseline
py -3 scripts\run_simulation.py --controller erl --robots 20 --dynamic-obstacles
```

### Charging-loop defect found and fixed in Phase 5

Training the policy surfaced a real defect in the rule-based charging layer, which had been quietly costing the A* baseline tasks too.

A robot asks for a station when its battery is low **or** when its remaining task needs more energy than it currently holds. But a station only charges *up to* `charging_target` (80% by default). So a robot whose task was simply long would be sent to a station, receive nothing or almost nothing, release it, and request it again on the very next step -- shuttling back and forth forever and occupying a station the whole time. One 300-step, ten-robot episode recorded **392 charging "sessions"**.

Two guards fix it, both in `_make_charging_decisions`:

- a trip is only worth making if charging would actually deliver energy, i.e. the battery is below the charging target;
- after a completed session the robot is marked `recently_topped_up`, which suppresses the *task-energy* rule until the battery genuinely runs down to the low-battery threshold. A second trip cannot supply what the first one could not.

Depleted robots behave exactly as before, and all Phase 1-6 tests still pass. The effect on the existing A* controller alone, over 400 steps:

| Scenario | Completion before | Completion after | Charging sessions before | after |
| --- | --- | --- | --- | --- |
| 10 robots, battery 40 | 70% | **90%** | 6 | 9 |
| 10 robots, battery 60 | 80% | **90%** | 186 | **5** |
| 20 robots, battery 40 | 85% | **100%** | 506 | **17** |
| 20 robots, battery 60 | 90% | **90%** | 216 | **10** |

Any energy or charging figure measured before this fix should be re-measured.

### Current limitations of Phase 7

- The policy controls navigation only. When to charge, which station to use, and queueing remain rule-based, so an energy-management *decision* policy is still future work.
- Distance fields describe the static map. With `--dynamic-obstacles`, the gradient feature can point at a moving obstacle; the policy has to route around it using its local blocked-direction features, which is the intended challenge rather than an oversight.
- Fitness is measured on one episode per generation. The held-out validation that promotes the champion is what keeps a lucky seed from being crowned, but per-generation fitness in the log is noisy by nature.
- This is centralised training with decentralised execution of a *shared* policy; robots do not communicate, and there is no MAPPO-style centralised critic.

## Run tests

```powershell
$env:PYTHONPATH = "$PWD\src"
py -3 -m pytest -q
```

## Configuration

Edit [configs/default_config.yaml](configs/default_config.yaml) to change map width/height, shelf rectangles, robot and obstacle counts, cell size, speed, seed, and simulation limits. The simulation runs ten robots by default and scales to 10-20 by changing `simulation.robot_count`. Shelf racks, charging station count, battery capacity and the per-cell energy cost are all set in the same file.

## Structure

- `src/warehouse_swarm/config.py`: typed YAML configuration loading.
- `src/warehouse_swarm/environment/`: warehouse, robot, obstacle, and task models.
- `src/warehouse_swarm/planning/astar.py`: rendering-independent grid A* baseline.
- `src/warehouse_swarm/simulation/`: orchestration, metrics, and Pygame renderer.
- `src/warehouse_swarm/rl/`: Gymnasium environment, reward/observation definitions, PPO training, and evaluation helpers.
- `src/warehouse_swarm/multi_robot/`: deterministic multi-robot state, metrics, conflict resolution, and A* action coordination.
- `src/warehouse_swarm/multi_robot/charging.py`: station model and reservation/queue manager.
- `src/warehouse_swarm/multi_robot/battery_coordinator.py`: battery-aware coordinator and rule-based charging layer.
- `src/warehouse_swarm/multi_robot/dynamic_obstacle.py`: deterministic moving obstacle model.
- `src/warehouse_swarm/multi_robot/dynamic_coordinator.py`: dynamic obstacle safety and A* replanning layer.
- `src/warehouse_swarm/erl/`: Evolutionary Reinforcement Learning package.
  - `fields.py`: breadth-first distance fields that replace per-step A* in the training loop.
  - `fast_coordinator.py`: field-based coordinator; identical rules, ~15x faster steps.
  - `observation.py`, `rewards.py`: the 30-value shared observation and the energy-aware reward.
  - `env.py`: vectorised multi-robot training environment.
  - `policy.py`: NumPy Q-network shared by the population and the learner.
  - `population.py`: selection, crossover, and mutation over flat genomes.
  - `replay.py`, `learner.py`: shared replay buffer and the Double DQN gradient learner.
  - `rollout.py`: episode rollouts, serial or across worker processes.
  - `trainer.py`: the ERL training loop, checkpointing, and logging.
  - `policy_coordinator.py`: drives the Pygame simulation with a trained policy.
  - `evaluation.py`: like-for-like controller comparison.
  - `config.py`: loads `configs/erl_config.yaml`.
- `scripts/run_simulation.py`: interactive entry point (`--controller astar|erl`).
- `scripts/train_erl.py`: ERL / neuroevolution training entry point.
- `scripts/evaluate_erl.py`: ERL vs A* vs greedy vs random comparison.
- `scripts/plot_erl.py`: training curves and comparison figures.
- `src/warehouse_swarm/live/`: the live operations console.
  - `shelves.py`: named shelf blocks, their access points, and dispatch bays.
  - `operations.py`: continuous jobs, per-robot statistics, operator reassignment, recovery.
  - `theme.py`, `widgets.py`: palette, fonts, and the dropdown/button/gauge toolkit.
  - `app.py`: layout, cached floor rendering, interpolated motion, interaction.
- `scripts/run_live.py`: live console entry point.
- `scripts/train_ppo.py`: PPO training entry point.
- `scripts/evaluate_ppo.py`: saved-model evaluation entry point.
- `scripts/compare_baselines.py`: random, A*, and PPO comparison entry point.
- `scripts/evaluate_multi_robot.py`: headless random/A* multi-robot evaluation entry point.
- `scripts/evaluate/evaluate_battery.py`: headless battery and charging evaluation entry point.
- `scripts/evaluate/evaluate_dynamic_obstacles.py`: headless dynamic obstacle evaluation entry point.
- `tests/`: deterministic foundation tests.

## Current limitations

- A* proposals plan around current robot occupancy but do not negotiate joint paths; safety comes from the conflict resolver rather than from cooperative planning.
- Dynamic obstacles follow simple horizontal and vertical patterns.
- The learned controller of Phase 7 covers navigation; charging decisions, station choice, and queueing remain rule-based.
- There is no MAPPO-style centralized critic, no inter-robot communication, and no live destination-assignment UI.
- Robot motion is a simple kinematic model on a grid path.

## Planned milestones

1. ~~Extend the environment to a reliable multi-robot simulator with shared-policy-compatible observations and deterministic conflict resolution.~~ (Phase 4)
2. ~~Add battery consumption, charging stations, reservation/queue management, and energy metrics.~~ (Phase 5)
3. ~~Add dynamic obstacles and replanning.~~ (Phase 6)
4. ~~Add a population-based learned navigation controller with quantitative baselines.~~ (Phase 7, Evolutionary Reinforcement Learning)
5. Extend the learned policy to energy-management decisions: when to abandon a task to charge, and which station to claim.
6. Add MAPPO-style centralized training with decentralized execution, and compare against ERL.
7. Add a live interface for assigning a new destination to any robot.
