# SkySaviors — Swarm-Rescue

An autonomous swarm-of-drones controller for the **Swarm-Rescue** competition: 10 identical
drones explore an unknown, collapsed-building map, find wounded people, and carry them back to a
rescue center — entirely on their own, scored on people rescued, area explored, drone health, and
speed.

- [The Competition](#the-competition)
- [My Approach](#my-approach)
- [Results](#results)
- [Running It](#running-it)
- [Installation](#installation)
- [Credits](#credits)

---

# The Competition

## Mission

Explore an unknown area (the basement of a collapsed building), detect injured people, and guide
them to the rescue center. Each team controls a fleet of **10 drones** equipped with sensors and a
communication system, and must **program their intelligence so they are 100% autonomous** — no human
in the loop.

The drones have to collaborate, manage failures, communication losses, and unforeseen events. All
development happens **exclusively inside the simulation environment** (built on a modified
[Simple-Playgrounds](https://github.com/mgarciaortiz/simple-playgrounds) with the Pymunk physics
engine — so drones have mass and inertia and collisions are real), across maps of increasing
complexity.

The final evaluation is run by the organizers on **several unknown maps** not available to the
contestants. Every submission is run on the same computer and scored on performance.

## What the drones perceive

- **Lidar** — 360° field of view, 181 rays, 300 px range (noisy). Used for walls and obstacles.
- **Semantic sensor** — 360°, 35 rays, 200 px range. Detects `WoundedPerson`, `RescueCenter`, and
  other `Drone`s (and whether a wounded is already `grasped`), but **not walls**.
- **Positioning** — absolute GPS + magnetic compass, and a relative odometer.
- **Health** — each drone loses life points on collision and is destroyed at zero.

## Special zones

Maps can contain zones that make the mission harder: **no-communication** zones (drones can't talk),
**no-GPS** zones (absolute positioning vanishes), and **kill** zones (instant drone destruction).

## Scoring

A mission ends at the max timestep limit or the max walltime limit. The score combines:

- **✅ Rescued** — % of injured people returned to the rescue center.
- **🗺️ Exploration** — % of the map explored.
- **❤️ Health return** — % of drone health remaining (inside the return area at the end).
- **⏱️ Efficiency** — time remaining if everyone is rescued and the map fully explored.

---

# My Approach

Every drone runs the **same** code (`MyDroneEval`), so coordination is fully **decentralised** — the
swarm agrees by sharing state over the radio, not through any central brain.

| File | What it does |
|------|--------------|
| `solutions/my_drone_eval.py`   | Entry point the launcher grades (inherits `MyDroneRescue`). |
| `solutions/my_drone_rescue.py` | The brain: state machine, task allocation, navigation, grabbing, robustness. |
| `solutions/mapping.py`         | Occupancy grid (log-odds), frontier detection, and A\* path planning. |
| `solutions/pose_tracker.py`    | GPS + odometer fusion to keep a position estimate even in no-GPS zones. |

**Localisation.** `pose_tracker.py` integrates the odometer every step and corrects toward
GPS/compass when available (a complementary filter). Entering a no-GPS zone, the drone dead-reckons
on odometry alone, then re-anchors hard the moment GPS returns.

**Shared map.** Each drone builds a log-odds occupancy grid from its lidar (`mapping.py`: free vs
wall vs unknown). Drones within radio range trade and merge grids, so the swarm converges on one
shared picture of the world — along with discovered wounded, the rescue-center location, and
suspected danger zones.

**Exploration.** Frontiers (the free/unknown border) are clustered into a few targets; each drone
picks a far, large, *reachable* one — biased so the swarm fans out instead of bunching. Frontier
slivers hugging walls (a lidar artifact) are filtered so drones don't ping-pong against walls.

**Task allocation.** Known wounded are matched to drones by a deterministic greedy "who's closest"
assignment that every drone computes independently, so they don't fight over the same victim. The
semantic sensor's `grasped` flag prunes anyone already being carried.

**Navigation (A\*).** Paths are planned with A\* on the occupancy grid inflated by the drone radius;
it nudges goals out of walls, forbids diagonal corner-cutting, weights for speed, and staggers
replans across drones. A holonomic controller then *strafes* straight at each waypoint (forward +
lateral) instead of turn-then-drive — smoother and it clips fewer walls. A reactive lidar layer is
the last line of defence.

**Grabbing.** The grasper attaches on physical contact while held at `1`, so a drone homes on a
wounded with the semantic sensor, holds `grasper = 1`, drives in until it catches, then carries it to
the rescue center and releases.

**End-game.** In the final stretch of the time budget, drones stop searching and park in the
**return area** (steering by the visible rescue center), because end-of-mission health *inside that
area* counts toward the score. They keep avoiding each other so they don't pile up.

**Robustness.** Drone-to-drone avoidance cuts collisions; a teammate that suddenly vanishes while
close and healthy is flagged as a likely **kill zone** and routed around; the no-comms case degrades
gracefully because every drone already acts on its own local map.

---

# Results

Benchmarked over **3 rounds each** on the two intermediate maps, with and without special zones.
Scores use the competition's per-config scoring (each criterion on a 0–100 scale).

| Map | Zones | Rescued | Exploration | Mean health | Drones lost | Config score |
|-----|-------|:-------:|:-----------:|:-----------:|:-----------:|:------------:|
| Intermediate 01 | none                | 0%    | ~73% | 85% | **0%** | **20.7** |
| Intermediate 01 | no-GPS              | 0%    | ~72% | 76% | **0%** | **14.4** |
| Intermediate 02 | none                | ~32%  | ~61% | 77% | **0%** | **31.7** |
| Intermediate 02 | no-comms + **kill** | ~42%  | ~72% | 76% | **0%** | **35.9** |

![Per-config performance breakdown](img/results_performance.png)

**Highlights:**

- **Zero drones lost in every single round** — including the kill-zone map. The robustness layer
  (collision avoidance + kill-zone inference) kept the full fleet of 10 alive across all 12 runs.
- **Strongest performance under the hardest conditions** (Intermediate 02 with no-comms + kill
  zone), showing the decentralised design holds up when communication and safety guarantees break
  down.
- **Consistently high exploration** (~60–73%) across maps and zones, driven by the fan-out frontier
  strategy and the shared occupancy grid.

> Numbers above are run averages from `team006_stats.csv`. Per-round values vary; the official
> competition evaluation is on separate, organizer-held maps.

---

# Running It

```bash
conda activate swarm
python src/swarm_rescue/launcher.py --config config/four_maps.yml
```

Set `DRONE_DEBUG=1` to draw each drone's goal + planned path and pop an occupancy-grid view for
drone 0 (off by default so submission runs stay fast):

```bash
DRONE_DEBUG=1 python src/swarm_rescue/launcher.py --config config/four_maps.yml
```

---

# Installation

See [`INSTALL.md`](INSTALL.md) for full setup instructions, and [`CHANGELOG.md`](CHANGELOG.md) for the
simulator version history.

---

# Credits

The **Swarm-Rescue** simulation environment, maps, and competition framework were created by
Emmanuel Battesti — see the [original repository](https://github.com/emmanuel-battesti/swarm-rescue)
and [competition website](https://emmanuel-battesti.github.io/swarm-rescue-website/). This repository
contains the **SkySaviors** drone controller (under `src/swarm_rescue/solutions/`) built on top of
that environment.
