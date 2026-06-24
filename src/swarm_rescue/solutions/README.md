# SkySaviors — Swarm Rescue solution

Our drone controller for the **Swarm-Rescue** competition. A fleet of 10 identical
autonomous drones explores an unknown map, finds wounded people, and carries them
back to the rescue center — scored on people rescued, area explored, drone health,
and speed. Special zones (no-comms, no-GPS, instant-kill) make it harder.

Every drone runs the *same* code (`MyDroneEval`), so all coordination is
decentralised — they agree by sharing state over the radio, not by any central
brain.

## Files

| File | What it does |
|------|--------------|
| `my_drone_eval.py` | Entry point the launcher grades (inherits `MyDroneRescue`). |
| `my_drone_rescue.py` | The brain: state machine, task allocation, navigation, grabbing, robustness. |
| `mapping.py` | Occupancy grid (log-odds), frontier detection, and A* path planning. |
| `pose_tracker.py` | GPS + odometer fusion so we keep a position estimate even in no-GPS zones. |

## Approach in short

**Localisation.** `pose_tracker.py` integrates the odometer every step and
corrects toward GPS/compass when they're available (a complementary filter).
When a drone enters a no-GPS zone the GPS vanishes, so it dead-reckons on
odometry alone, then re-anchors hard the moment GPS comes back.

**Shared map.** Each drone builds an occupancy grid from its lidar
(`mapping.py`, log-odds: free vs wall vs unknown). Drones in radio range trade
their grids and merge them, so the whole swarm converges on one shared picture
of the world. They also share discovered wounded, the rescue-center location,
and suspected danger zones.

**Exploration.** Frontiers (the free/unknown border) are clustered into a few
target points; a drone picks a far, large, *reachable* one — biased so the swarm
fans out. Frontier slivers hugging walls (a lidar artifact) are filtered out so
drones don't ping-pong against walls.

**Task allocation.** Known wounded are assigned to drones by a deterministic
greedy "who's closest" match that every drone computes independently, so they
don't fight over the same victim. The semantic sensor's `grasped` flag (visible
to *other* drones) prunes anyone already being carried.

**Navigation (A\*).** Paths are planned with A* on the inflated occupancy grid
(walls fattened by the drone radius). It nudges a goal out of a wall if needed,
forbids diagonal corner-cutting, and is weighted for speed; replans are
staggered across drones. A holonomic controller then *strafes* straight at each
waypoint (forward + lateral) instead of turning-then-driving, which is smoother
and clips fewer walls. A reactive lidar layer is the last line of defence.

**Grabbing.** The grasper attaches on *physical contact* while the `grasper`
actuator is held at `1`. So a drone homes on the wounded with the semantic
sensor, holds `grasper = 1`, and drives in until it catches — then carries it to
the rescue center (found again via semantic) and releases.

**End-game.** In the final stretch of the time budget, drones stop searching and
park in the **return area** (steering by the visible rescue center, drift-proof),
because end-of-mission health *inside that area* is part of the score. They keep
avoiding each other so they don't pile up and grind.

**Robustness.** Drone-to-drone avoidance (via the semantic sensor) cuts
collisions; a teammate that suddenly vanishes while close and healthy is flagged
as a likely **kill zone** and routed around; the no-comms case degrades
gracefully since drones already act on their own local map.

## Running it

```bash
conda activate swarm
python src/swarm_rescue/launcher.py --config config/four_maps.yml
```

Set `DRONE_DEBUG=1` to draw each drone's goal + planned path on the window and
pop an occupancy-grid view for drone 0:

```bash
DRONE_DEBUG=1 python src/swarm_rescue/launcher.py --config config/four_maps.yml
```

(Debug is **off** by default so normal/submission runs stay fast.)
