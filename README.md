# Multi-Agent Autonomous Delivery Fleet with Dynamic Task Allocation Using Evolutionary Reinforcement Learning

A fleet of autonomous robots runs the delivery operation of a warehouse: picking orders from the shelves to the packing stations and putting stock away from the receiving docks. Every robot is an independent learning agent. It chooses which order to take, bids for it against its team-mates, picks its own way through busy aisles, manages its battery, and takes over the work of a robot that breaks down. The policies are trained by **cooperative coevolution of cross-entropy-method populations combined with CEM-RL**, and compared against conventional reinforcement learning (Double DQN) and against hand-written dispatchers.

The question the project is built around: **a robot that does what is best for itself is not doing what is best for the fleet.** Chasing the nearest high-value order looks optimal to one robot and wastes a trip when three robots have the same idea. The experiments measure that gap directly by running the same agents under a cooperative auction and under a competitive race.

![Warehouse fleet console](results/console_preview.png)

> An earlier milestone of this project (a grid warehouse with A*, PPO and a first ERL controller) is still here, still tested, and documented in [docs/WAREHOUSE_LEGACY.md](docs/WAREHOUSE_LEGACY.md). Everything below is the delivery fleet.

## Quick start (Windows): double-click

| Double-click | What it does |
| --- | --- |
| **FLEET_CONSOLE.bat** | The live warehouse console. Start here. |
| **TRAIN_FLEET.bat** | Trains every team used in the comparison (about 50 minutes) |
| **EVALUATE_FLEET.bat** | Runs every team and baseline on held-out shifts and draws the figures |
| **FIX_ENVIRONMENT.bat** | Finds a working Python and installs what is missing |

Each launcher finds a Python that already has the packages and uses it. From a terminal (use whichever Python has the packages; on the development machine that is `py -3.12`):

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 scripts\run_warehouse.py                 # live console
py -3.12 scripts\train_fleet.py --suite           # train everything
py -3.12 scripts\evaluate_fleet.py                # held-out comparison -> results\fleet_evaluation.csv
py -3.12 scripts\plot_fleet.py                    # figures -> results\fleet_*.png
py -3.12 -m pytest -q tests\test_fleet.py         # tests
```

The console, the baselines and the gradient-free methods need only NumPy, NetworkX, PyYAML and Pygame. PyTorch is needed for the gradient methods (`ccem_rl`, `cem_rl`, `dqn`); PettingZoo only for the optional MARL interface.

## The live console

`FLEET_CONSOLE.bat` or `py -3.12 scripts\run_warehouse.py` opens a shift on the warehouse floor: a status bar, the floor, a fleet dock, and a tabbed panel on the right.

**On the floor**

- **Racks** stand between the picking aisles; the three wide cross-aisles are the only places a robot can change aisle. Aisles are lettered A-N, bays numbered down the side.
- **Docks** (teal, top) are where put-away orders start. **Packing stations** (blue, bottom) are where picks are delivered. **Chargers** (yellow) show bays in use and robots queueing.
- **Orders** wait as diamonds against the rack: grey standard, amber express, red urgent. A blinking diamond is past its deadline.
- **Slow aisles** are shaded amber to red; a warning triangle marks a blocked one.
- **Robots** carry their number, a battery gauge, and a coloured tag for the load on board. Every robot's route is drawn; the selected robot's is highlighted, with the delivery leg that follows.

**Robot tab**: inspect one robot (state, order and deadline, position, deliveries, own score, distance, energy, yields, wasted trips, breakdowns, utilisation) and command it:

- **Send** it to any packing station, dock, charger or shelf
- **Assign** it a specific open order (the previous claimant stands down)
- **Send to charger**, **Break down** / **Repair now**

**Operations tab**: run the shift.

- **Controller**: every trained team and every baseline, swapped while the fleet is moving
- **Protocol**: cooperative auction or competitive race
- **Scenario**: normal shift, congested aisles, frequent breakdowns, order surge
- **Fleet size**: 4 to 16 robots
- **Orders**: add a pick or put-away of any priority, or a surge of eight
- **Block aisle** / **Clear blocks**
- **Open orders**: the live queue with deadline and claimant; click a row to give that order to the selected robot

| Mouse / key | |
| --- | --- |
| Click a robot or its chip | Select it |
| Right-click the floor | Send the selected robot there |
| Middle-click, `Shift`+right-click or `U` | Urgent order at that shelf or dock |
| `B` | Block the aisle under the mouse |
| `C` / `Shift+C`, `M` | Next / previous controller, switch protocol |
| `F`, `G` | Break or repair the selected robot, send it to charge |
| `SPACE`, `+`, `-` | Pause, faster, slower |
| `TAB`, `1`-`9` | Select a robot |
| `R`, `L`, `T`, `O` | Show or hide routes, labels, congestion, orders |
| `F1`, `F2` | Robot tab, Operations tab |
| `F5`, `ENTER` | Run the shift again, go to the next shift |

The fastest way to see the project's point: let a cooperative team run for a minute, switch the protocol to **Competitive race**, and watch **WASTED TRIPS** start counting as robots race each other to the same orders.

## The environment

**Floor.** A NetworkX aisle graph: 14 parallel picking aisles of 9 bays, joined by three cross-aisles (top, middle, bottom) that are faster and wider than the picking aisles. Because robots can only change aisle on a cross-aisle, a slow or blocked aisle is a real detour. Two receiving docks on the top cross-aisle, four packing stations on the bottom one, four charging stations with two bays each. The lower shelves, nearest packing, are the fast-pick zone and are ordered from more often.

**Orders.** About 70 a shift for 8 robots, slightly more than the fleet can carry, with two surges. Seven in ten are **picks** (shelf to packing station); the rest are **put-aways** (dock to shelf). Each has a priority (standard, express, urgent, worth 1, 2 and 4) and a deadline that is tighter the higher the priority. Late deliveries lose value. **Priorities change**: an order can be escalated while it waits, which raises its value and pulls its deadline in.

**Congestion.** Every aisle segment has a travel-time multiplier that changes through the shift, standing for the people and forklifts that share the floor: two pick waves that hit the fast-pick zone and the cross-aisles hardest (so the nominally fastest way is often the wrong one), slowly varying noise, and random blockages that all but close a segment for a while. Robots add to it: a segment slows as it fills beyond one robot per lane.

**Energy.** Driving costs battery by distance and by time, so sitting in a slow aisle is not free, and carrying a load costs more. A robot that runs flat is stranded for 100 ticks and the fleet is fined.

**Breakdowns.** Robots fail at random, about three times a shift across the fleet. A failed robot's order returns to the pool at the spot where it stopped, and has to be re-collected by someone else.

**Safety.** Robots keep a following distance in a lane and cannot overtake; one robot crosses a junction per tick, and urgent loads go first. An order a robot cannot afford on its remaining battery is masked for every controller alike.

Everything exogenous (orders, escalations, breakdowns, congestion) is generated from the shift's seed before the shift starts, so two controllers evaluated on the same seed face exactly the same shift.

## How a robot decides

A robot never outputs a raw action. It **scores options**, and the highest score wins:

- **Task decision**, whenever it is idle: up to six candidate orders, plus *recharge* and *wait*. Each option is a 20-number description: time to the pickup, delivery time, priority, slack before the deadline, the order's age, how many team-mates are better placed for it, how many are already chasing it, battery left after the job, congestion at the pickup, and fleet-wide context (queue length, share of urgent orders, charger load, how busy the floor is).
- **Route decision**, at every junction where there is a choice: the ways on that do not detour too far. Each is described by 13 numbers: its detour, its congestion, how full it is, the state of the segment after it, the floor-wide estimate of the time to the target that way, how urgent the load is, and the battery.

The policy is two small MLPs (a task head and a route head, about 1,070 weights in total) stored as one flat vector. That vector is what evolution samples and what the gradient learner differentiates.

**Negotiation** is what turns scores into assignments:

| Protocol | |
| --- | --- |
| **Auction** (cooperative) | Idle robots bid their scores. Each order goes to the highest bidder, losers re-bid on what is left, and a claimed order is off the table for everyone else. |
| **Race** (competitive) | No claims. Each robot heads for whatever it scores highest. If two chase the same order the first to arrive gets it, and the other has wasted the trip. |

## The learning algorithms

All four evolutionary variants are built from the same two ingredients, switched on or off, so they can be compared like for like.

| Method | Coevolution (one policy per robot) | Gradient steps (the "RL" in CEM-RL) | |
| --- | --- | --- | --- |
| **`ccem_rl`** | yes | yes | **The main algorithm** |
| `ccem` | yes | no | Ablation |
| `cem_rl` | no | yes | Ablation |
| `cem` | no | no | Plain cross-entropy method |
| `dqn` | no | gradient only | **Conventional RL baseline**: Double DQN with shared parameters and epsilon-greedy exploration, no evolution |

**Cross-entropy method (CEM).** Keep a Gaussian over policy weights. Each generation, sample a population, run each sample for a shift, keep the best half, and refit the Gaussian to them.

**CEM-RL** (Pourchot and Sigaud, 2019) adds reinforcement learning to that loop. A shared critic, a Double DQN over option features, is trained on the transitions every robot generates. A share of each generation's samples then takes policy-gradient steps against that critic before being evaluated, so the population contains both pure mutations and gradient-improved individuals, and selection keeps whichever actually did better. The original uses TD3 on continuous actions; this is the discrete-option equivalent.

**Cooperative coevolution.** Each robot has its own population (a "species"). An individual is evaluated by putting it on a team with the current best of every other species and running a shift; its fitness is how the *fleet* did. Every candidate of a generation faces the same shift, so differences in fitness reflect the candidates rather than the luck of the draw.

**`ccem_rl` puts them in sequence.** The first half of training is CEM-RL on one shared policy, where every robot runs the candidate and selection is reliable. The population then splits into one species per robot, seeded from the shared policy, and the species are coevolved without gradient steps.

**Individual versus fleet** is set by the training mode:

| Mode | Protocol | A robot's fitness |
| --- | --- | --- |
| `cooperative` | auction | the fleet's score |
| `mixed` | auction | half fleet, half its own |
| `competitive` | race | only its own score |

## Results

Seven training runs with the shipped settings (8 robots, 120 generations, 5 to 8 minutes each on a 16-core laptop), then every team and every baseline on the **same 40 held-out shifts** per scenario. Fleet score is delivered value (priority-weighted, reduced when late) minus energy, stranding fines and a penalty for undelivered orders; +/- is the standard error over the 40 shifts. Full table: `results/fleet_evaluation.csv`.

**Normal shift, 8 robots**

| Controller | Fleet score | Delivered | On time | Urgent on time | Energy / delivery | Wasted trips |
| --- | --- | --- | --- | --- | --- | --- |
| **CCEM-RL, cooperative** (main) | 73.7 +/- 1.4 | 58.4 | 73% | 31% | 14.7 | 0 |
| CCEM-RL, mixed | 73.8 +/- 1.5 | 58.4 | 73% | 33% | 14.7 | 0 |
| CCEM-RL, competitive | 72.2 +/- 1.6 | 57.3 | 75% | 35% | 15.2 | 26.6 |
| CCEM (no gradients) | 73.3 +/- 1.4 | 58.8 | 73% | 31% | 14.7 | 0 |
| CEM-RL (no coevolution) | 73.9 +/- 1.4 | 58.7 | 71% | 29% | 14.7 | 0 |
| Plain CEM | 71.6 +/- 1.3 | 58.6 | 70% | 26% | 14.8 | 0 |
| Dispatcher, auction (hand-tuned) | 70.0 +/- 1.4 | 59.1 | 66% | 30% | 14.4 | 0 |
| Dispatcher, race | 64.9 +/- 1.5 | 55.3 | 62% | 34% | 15.8 | 68.2 |
| Greedy, auction | 60.4 +/- 1.5 | 57.9 | 67% | 23% | 14.8 | 0 |
| Greedy, race | 55.5 +/- 1.4 | 55.7 | 67% | 26% | 15.4 | 63.5 |
| DQN (conventional RL) | 36.5 +/- 1.5 | 42.0 | 63% | 22% | 15.7 | 0 |
| Random | 0.5 +/- 1.7 | 39.1 | 30% | 7% | 21.6 | 0 |

**Fleet score under stress, and at other fleet sizes** (teams trained only on normal shifts with 8 robots)

| Controller | Congested aisles | Frequent breakdowns | Order surge | 6 robots | 12 robots |
| --- | --- | --- | --- | --- | --- |
| CCEM-RL, cooperative (main) | 46.1 | 63.7 | 51.2 | 49.5 | 115.1 |
| CCEM-RL, mixed | 46.9 | 64.1 | 52.8 | 50.0 | 117.5 |
| CCEM-RL, competitive | 46.8 | 62.8 | 47.8 | 48.5 | 114.0 |
| CCEM (no gradients) | 45.6 | 64.1 | 52.6 | 49.7 | 116.4 |
| CEM-RL (no coevolution) | 45.8 | 64.6 | 52.1 | 49.8 | 116.8 |
| Plain CEM | 44.5 | 63.4 | 51.5 | 48.9 | 116.3 |
| Dispatcher, auction | 41.8 | 60.7 | 49.7 | 49.3 | 110.0 |
| Dispatcher, race | 37.9 | 57.7 | 39.9 | 46.0 | 99.6 |
| Greedy, auction | 34.7 | 50.0 | 33.7 | 40.2 | 94.3 |
| DQN | 12.8 | 33.3 | 3.3 | 20.8 | 55.9 |

Standard errors on these are 1 to 2.4 points.

![Training curves](results/fleet_training_curves.png)
![Controller comparison](results/fleet_comparison.png)
![Cooperative versus competitive](results/fleet_cooperation.png)

What this supports, and what it does not:

- **The evolved teams beat the hand-tuned dispatcher, by a modest margin.** On a normal shift 72 to 74 against 70.0, with on-time delivery up from 66% to 70-75% for the same number of deliveries. The lead is clearer in congested aisles (about 46 against 41.8) and with 12 robots (114 to 118 against 110.0), and it disappears with 6 robots (about 49.5 against 49.3). The dispatcher is a serious opponent: its eight weights were tuned by a CEM search on this floor, and it routes on the same floor-wide congestion estimate the learned policy is given.
- **Evolutionary RL beats conventional RL by a wide margin here.** Double DQN never gets past 37, below even the greedy rule, and its validation curve is flat and noisy from the start. The DQN learner is given a noisy signal (a share of the team's reward between its own decisions) and optimises a discounted proxy; evolution optimises the fleet score directly. DQN used a third as many episodes (7,680 against 23,040), but a flat curve gives no reason to think more would have closed the gap.
- **Cooperation is worth more than the choice of policy.** Putting the *same* dispatcher under the race protocol costs 5 points on a normal shift, 4 in congested aisles, 10 in a surge and 10 with 12 robots, with 50 to 70 wasted trips a shift.
- **Selfish agents learn to limit the damage, but not to remove it.** The competitively trained team wastes 27 trips a shift where the dispatcher under the same protocol wastes 68: it has learned to leave alone the orders that team-mates are closer to. That is enough to stay within 1.5 points of the cooperative team on a normal shift; in a surge it falls 3.4 points behind. It delivers more urgent orders on time (35% against 31%), because urgent orders are where a robot's own score is made, and pays for it in energy and wasted trips.
- **The four evolutionary variants cannot be told apart.** CCEM-RL, CCEM, and CEM-RL are within half a point of each other on a normal shift, well inside the standard error. Plain CEM was about 2 points lower in the first run, but over three independent runs each (seeds 7-9) CCEM-RL averaged 73.5 and plain CEM 73.1 on the held-out shifts, a difference well inside the 2-point spread between runs. So on this problem **neither the gradient steps nor the per-robot species give a measurable gain over a shared CEM policy**: the robots are identical, so one good shared policy leaves little to specialise, and the critic the gradient steps follow is the same kind of learner that, as DQN, only reaches 37. This is reported as measured, not as hoped.
- **Model selection matters more than it should.** Validation uses 12 shifts and moves by several points between checks, and the curves are flat from about generation 15. A coevolution run that kept "the best validated team" at first kept a lucky snapshot from before the split into species, making it identical to the run without coevolution. Coevolution runs now only consider teams validated after the split.
- **Gradient steps are applied only before the split.** In the earlier city version of this project, leaving them on once each robot had its own species made the fleet score fall steadily: a candidate is then one robot in eight, selection is too noisy to reject a bad gradient step, and the species drift toward the critic's weaker policy. That experiment was not repeated on the warehouse floor.
- **Teams generalise across conditions.** Trained with 8 robots on normal shifts, they hold or extend their lead with 12 robots and under more congestion, more breakdowns and more orders than they ever saw.

### Limitations

- One floor layout. A policy is tied to the layout it learned; change it and retrain.
- The lead over the dispatcher is a few points, about two to three standard errors on a normal shift. It is consistent across scenarios, but it is not large.
- Urgent orders are late about two times in three for every controller. Their deadlines are tight and the fleet is deliberately over-subscribed.
- A robot carries one load at a time, and a claimed order is not re-auctioned unless its robot fails or the operator reassigns it.
- Each method was trained once (seed 7). Differences between the evolutionary variants are inside the noise; the gaps to DQN and to the race protocol are well outside it.
- Competitive and mixed runs report the final team, where the robots' own incentives ended up; cooperative runs report the best validated team (after the split, for coevolution runs).
- The console was exercised headlessly (every control driven by synthetic clicks and key presses, frames rendered to images), not by a person in a window.

## PettingZoo interface

`delivery_fleet.pettingzoo_env.DeliveryFleetEnv` is a standard `ParallelEnv` over the task-allocation decisions (it passes `parallel_api_test`), so MARL libraries built on PettingZoo can be pointed at the same warehouse:

```python
from delivery_fleet.pettingzoo_env import DeliveryFleetEnv
env = DeliveryFleetEnv()
obs, infos = env.reset(seed=1)
while env.agents:
    actions = {a: int(obs[a]["action_mask"].argmax()) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

## Configuration

[configs/fleet_config.yaml](configs/fleet_config.yaml) holds the floor, the fleet and the training settings. Useful command-line overrides:

```powershell
py -3.12 scripts\train_fleet.py --method ccem_rl --mode mixed
py -3.12 scripts\train_fleet.py --method ccem --generations 60          # no PyTorch needed
py -3.12 scripts\train_fleet.py --suite --only ccem_rl_cooperative dqn_cooperative
py -3.12 scripts\train_fleet.py --generations 4 --population 4 --workers 1    # smoke run
py -3.12 scripts\run_warehouse.py --controller ccem_rl_competitive --robots 12 --speed 20 --scenario surge
py -3.12 scripts\evaluate_fleet.py --episodes 60 --robots 6 12 16
```

Changing the layout (`floor.aisles`, `floor.bays`) or the fleet's workload means retraining.

## Structure

- `src/delivery_fleet/floor.py`: the aisle graph, zones, racks, all-pairs tables, the congestion model
- `src/delivery_fleet/sim.py`: the simulator: movement, orders, energy, breakdowns, the two protocols, operator commands, experience recording
- `src/delivery_fleet/policy.py`: the scoring networks and the hand-written controllers
- `src/delivery_fleet/rollout.py`: episodes across worker processes; the stress scenarios
- `src/delivery_fleet/learner.py`: the PyTorch critic and the batched CEM-RL actor update
- `src/delivery_fleet/trainer.py`: CEM, cooperative coevolution, the training loop
- `src/delivery_fleet/evaluation.py`: held-out comparison
- `src/delivery_fleet/pettingzoo_env.py`: the PettingZoo wrapper
- `src/delivery_fleet/console.py`, `theme.py`, `widgets.py`: the Pygame console
- `scripts/`: `run_warehouse.py`, `train_fleet.py`, `evaluate_fleet.py`, `plot_fleet.py`
- `scripts/trace_decision.py`: prints one complete state -> action -> reward -> next-state cycle of a trained robot
- `scripts/run_extra_experiments.sh`, `evaluate_seeds.py`: independent seeds (8, 9) and exploration-sensitivity runs
- `scripts/make_diagrams.py`, `make_report_figures.py`, `make_numbers_tex.py`: figures and numbers for the report
- `tests/test_fleet.py`: 26 tests covering the floor, the simulator's invariants, both protocols, redistribution, operator commands, the learner, the console and the PettingZoo API
- `src/warehouse_swarm/`, the other scripts and tests: the earlier milestone, see [docs/WAREHOUSE_LEGACY.md](docs/WAREHOUSE_LEGACY.md)
