"""
=====================================================================
  the actual drone brain
=====================================================================

Rough idea (all 10 drones run this exact same code):

  1. every drone keeps an occupancy grid and fills it from its lidar.
  2. drones within radio range trade their grids + whatever wounded they've
     spotted, so over time the whole swarm shares one map.
  3. position is kept by a little gps/odometer fusion thing (pose_tracker) so
     we don't fall apart inside the no-gps zones.
  4. if we know about wounded people, we do a quick greedy "who's closest"
     assignment so two drones don't fight over the same victim, then A* a path
     to it, grab it, and haul it back to the rescue center.
  5. if there's nobody to rescue we go stand on a frontier cell to explore.

It's a state machine on top of all that. Not super clever but it gets the job
done and (mostly) doesn't drive into walls.

note: we ONLY ever use measured_* values, never the true position. the pose
estimate lives in self.tracker.
"""

import math
import os
from enum import Enum
from typing import Optional

import cv2  # noqa: F401  (used by the DRONE_DIAG grid dump)

import arcade
import numpy as np

from swarm_rescue.simulation.drone.controller import CommandsDict
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.simulation.utils.utils import normalize_angle, clamp, circular_mean

from swarm_rescue.solutions.pose_tracker import PoseTracker
from swarm_rescue.solutions.mapping import OccupancyGrid


GRID_RES = 8          # cell size in px. 8 is a decent speed/detail tradeoff
GRID_SHARE_EVERY = 6  # only ship the (big) grid over comms every N steps
REPLAN_EVERY = 40     # replans are staggered by drone id so they don't bunch up
CLAIM_RADIUS = 60.0   # if another drone's target is this close, it's "theirs"
# we don't actually need to *arrive* at a frontier, just get near enough that
# we've seen past it. big radius = keep flowing to new areas, explore faster.
EXPLORE_REACHED = 70.0

# debug overlay: light target/path markers on the sim window + a shared-map
# (occupancy) window for drone 0. ON by default so it's easy to record; set
#   DRONE_DEBUG=0 python src/swarm_rescue/launcher.py ...
# to turn it off (DO THIS BEFORE SUBMITTING - the cv2 window counts as debug).
DEBUG_DRAW = os.environ.get("DRONE_DEBUG", "1") == "1"

# ---------------------------------------------------------------------- #
#  per-drone state logger (debugging)
#  Run with  DRONE_LOG=1 python src/swarm_rescue/launcher.py ...
#  -> writes a CSV of every drone's state + key events to DRONE_LOG_PATH.
# ---------------------------------------------------------------------- #
LOG_ENABLED = os.environ.get("DRONE_LOG", "") not in ("", "0")
LOG_PATH = os.environ.get("DRONE_LOG_PATH", "/home/adeesh/swarm_drone_log.csv")
LOG_SNAPSHOT_EVERY = 50          # periodic snapshot of each drone, in timesteps
_log_handle = None


def _logwrite(line: str):
    global _log_handle
    if not LOG_ENABLED:
        return
    if _log_handle is None:
        _log_handle = open(LOG_PATH, "w")
        _log_handle.write(
            "tick,id,event,state,x,y,health,carrying,"
            "tgt_x,tgt_y,exp_x,exp_y,path,n_wounded,stuck,grab_lock\n")
    _log_handle.write(line + "\n")
    _log_handle.flush()


class MyDroneRescue(DroneAbstract):

    class St(Enum):
        SEARCH = 1       # wandering / exploring frontiers
        GO_GRAB = 2      # heading to a known wounded
        RETURN = 3       # carrying someone back to the rescue center
        GO_HOME = 4      # end of mission: park in the return area for the health score

    def __init__(self,
                 identifier: Optional[int] = None,
                 misc_data: Optional[MiscData] = None,
                 **kwargs):
        super().__init__(identifier=identifier,
                         misc_data=misc_data,
                         display_lidar_graph=False,
                         **kwargs)

        self.tracker = PoseTracker()
        self.estimated_pose = Pose()        # kept in sync with tracker.pose

        self.grid = OccupancyGrid(size_area_world=self.size_area,
                                  resolution=GRID_RES,
                                  lidar=self.lidar())

        self.state = self.St.SEARCH
        self.tick = 0

        # world model
        self.known_wounded = []             # list of np.array([x, y])
        self.rescue_center_pos = None
        self.home = None                    # first place we got a gps fix
        self.team = {}                      # id -> last message dict

        # current intentions
        self.target = None                  # the wounded we're going for
        self.grab_lock = 0                  # hysteresis: stay committed to a grab
        self.grab_target = None             # the wounded position we locked onto
        self.explore_target = None
        self.explore_set_tick = -999
        self._blacklist = []                # frontier spots we couldn't reach: [(pt, tick)]

        # path following
        self.path = []
        self.path_goal = None
        self.last_replan = -999
        self.no_path_steps = 0              # how long A* has been failing in a row

        # pinned-drone detector
        self._progress_pos = None
        self._stuck = 0

        # state logging
        self._prev_state = None
        self._prev_carrying = False

        # release guard: only ever open the grasper at the rescue center
        self._release_now = False

        # filled by scan_semantic() each step
        self._sem_wounded = []              # (angle, dist, grasped)
        self._sem_rescue = []               # (angle, dist)
        self._sem_drones = []               # (angle, dist) of other drones

        # end-game timing (so we can head home before the buzzer)
        self.max_timestep = misc_data.max_timestep_limit if misc_data else 10 ** 9
        self.max_walltime = misc_data.max_walltime_limit if misc_data else 10 ** 9

        # robustness: track teammates so we can notice when one suddenly dies
        # (likely a kill zone) and steer the rest clear of that spot
        self.team_seen = {}                 # id -> {"pos", "tick", "health"}
        self.danger_zones = []              # suspected kill zones, world coords

    # ================================================================== #
    #  comms
    # ================================================================== #
    def define_message_for_all(self):
        share_grid = (self.tick % GRID_SHARE_EVERY == 0)
        # the wounded we've taken ownership of: the one we're carrying or have
        # firmly locked onto. Others must leave it alone (one drone per person).
        carrying = len(self.grasped_wounded_persons()) > 0
        claim = None
        if (carrying or self.grab_lock > 0) and self.grab_target is not None:
            claim = np.asarray(self.grab_target).copy()
        elif self.state == self.St.GO_GRAB and self.target is not None:
            claim = np.asarray(self.target).copy()
        msg = {
            "id": self.identifier,
            "pos": np.asarray(self.estimated_pose.position).copy(),
            "carrying": carrying,
            "claim": claim,
            "target": None if self.target is None else np.asarray(self.target).copy(),
            "explore": None if self.explore_target is None else np.asarray(self.explore_target).copy(),
            "wounded": [w.copy() for w in self.known_wounded],
            "rescue": None if self.rescue_center_pos is None else self.rescue_center_pos.copy(),
            "health": self.drone_health,
            "danger": [d.copy() for d in self.danger_zones],
            "grid": self.grid.grid if share_grid else None,
        }
        return msg

    def _ingest_messages(self):
        self.team = {}
        if self.communicator is None:
            return
        for raw in self.communicator.received_messages:
            payload = raw[1]
            if not isinstance(payload, dict):
                continue
            tid = payload.get("id")
            if tid is None:
                continue
            self.team[tid] = payload

            if payload.get("grid") is not None:
                self.grid.merge(payload["grid"])
            for w in payload.get("wounded", []):
                self.remember_wounded(w)
            if payload.get("rescue") is not None and self.rescue_center_pos is None:
                self.rescue_center_pos = np.asarray(payload["rescue"], dtype=float)
            for dz in payload.get("danger", []):       # share suspected kill zones
                self._remember_danger(dz)

        self._detect_kill_zone()

    def _detect_kill_zone(self):
        """If a teammate that was close, healthy and chatting a moment ago just
        vanishes, it most likely walked into a kill zone -> remember the spot so
        everyone routes around it. Guarded hard against false positives (comms
        drop, drones simply leaving range, drones that were already dying)."""
        # if OUR radio is down we can't tell "they died" from "we went deaf"
        if self.communicator_is_disabled():
            self.team_seen = {}
            return

        vanished = []
        for tid, last in self.team_seen.items():
            if tid in self.team:
                continue
            if self.tick - last["tick"] > 3:
                continue                                 # too long ago, ambiguous
            d = np.linalg.norm(np.asarray(last["pos"]) - self.estimated_pose.position)
            if d < 150 and last["health"] >= 10:
                # was well within range and healthy, yet gone -> suspicious
                vanished.append(last["pos"])

        # a whole cluster disappearing at once = a comms thing, not deaths
        if len(vanished) <= 2:
            for pos in vanished:
                self._remember_danger(pos)

        # refresh the record from this step's messages
        for tid, info in self.team.items():
            self.team_seen[tid] = {"pos": np.asarray(info["pos"]).copy(),
                                   "tick": self.tick,
                                   "health": info.get("health", 50)}
        # forget very stale entries
        self.team_seen = {k: v for k, v in self.team_seen.items()
                          if self.tick - v["tick"] < 30}

    def _remember_danger(self, pos):
        pos = np.asarray(pos, dtype=float)
        for d in self.danger_zones:
            if np.linalg.norm(d - pos) < 50:
                return
        self.danger_zones.append(pos)

    def _log(self, event=""):
        """Write one CSV row capturing this drone's state right now."""
        if not LOG_ENABLED:
            return
        p = self.estimated_pose.position
        carrying = 1 if len(self.grasped_wounded_persons()) > 0 else 0
        t, e = self.target, self.explore_target
        tx = f"{t[0]:.0f}" if t is not None else ""
        ty = f"{t[1]:.0f}" if t is not None else ""
        ex = f"{e[0]:.0f}" if e is not None else ""
        ey = f"{e[1]:.0f}" if e is not None else ""
        _logwrite(f"{self.tick},{self.identifier},{event},{self.state.name},"
                  f"{p[0]:.0f},{p[1]:.0f},{self.drone_health},{carrying},"
                  f"{tx},{ty},{ex},{ey},{len(self.path)},{len(self.known_wounded)},"
                  f"{self._stuck},{self.grab_lock}")

    # ================================================================== #
    #  perception
    # ================================================================== #
    def scan_semantic(self):
        """Read the semantic sensor, remember any wounded we see, and note the
        rescue center position if it's in view."""
        self._sem_wounded = []
        self._sem_rescue = []
        self._sem_drones = []

        det = self.semantic_values()
        if det is None:
            return

        pos = self.estimated_pose.position
        o = self.estimated_pose.orientation

        for d in det:
            if d.entity_type == DroneSemanticSensor.TypeEntity.WOUNDED_PERSON:
                self._sem_wounded.append((d.angle, d.distance, d.grasped))
                wx = pos[0] + d.distance * math.cos(o + d.angle)
                wy = pos[1] + d.distance * math.sin(o + d.angle)
                if d.grasped:
                    # someone is already carrying this one (the semantic still
                    # shows it as grasped to *other* drones) -> drop it from our
                    # list so nobody else goes chasing it
                    self.forget_wounded(np.array([wx, wy]))
                else:
                    self.remember_wounded(np.array([wx, wy]))

            elif d.entity_type == DroneSemanticSensor.TypeEntity.DRONE:
                self._sem_drones.append((d.angle, d.distance))

            elif d.entity_type == DroneSemanticSensor.TypeEntity.RESCUE_CENTER:
                self._sem_rescue.append((d.angle, d.distance))
                rx = pos[0] + d.distance * math.cos(o + d.angle)
                ry = pos[1] + d.distance * math.sin(o + d.angle)
                # keep refreshing it, the estimate gets better as we get closer
                self.rescue_center_pos = np.array([rx, ry])

    def remember_wounded(self, w):
        w = np.asarray(w, dtype=float)
        for i, kw in enumerate(self.known_wounded):
            if np.linalg.norm(kw - w) < 35.0:
                # weight the fresh sighting fairly heavily so the stored position
                # actually tracks a *moving* wounded instead of lagging behind it
                self.known_wounded[i] = 0.5 * kw + 0.5 * w
                return
        self.known_wounded.append(w)

    def forget_wounded(self, near_pt):
        near_pt = np.asarray(near_pt, dtype=float)
        self.known_wounded = [w for w in self.known_wounded
                              if np.linalg.norm(w - near_pt) > 40.0]

    # ================================================================== #
    #  task allocation  (decentralised, every drone runs the same thing)
    # ================================================================== #
    def allocate_target(self):
        if not self.known_wounded:
            return None

        # drop the wounded that some *other* drone has already claimed, or that
        # we recently gave up on as unreachable (blacklisted)
        free_targets = []
        for w in self.known_wounded:
            if self._is_blacklisted(w):
                continue
            taken = False
            for tid, info in self.team.items():
                if tid == self.identifier:
                    continue
                # a hard "claim" (carrying / locked-on) wins from further away;
                # a soft "target" (just heading over) wins from closer in
                c = info.get("claim")
                if c is not None and np.linalg.norm(np.asarray(c) - w) < CLAIM_RADIUS * 1.5:
                    taken = True
                    break
                t = info.get("target")
                if t is not None and np.linalg.norm(np.asarray(t) - w) < CLAIM_RADIUS:
                    taken = True
                    break
            if not taken:
                free_targets.append(w)

        if not free_targets:
            return None   # nothing free / everything blacklisted -> go explore

        # available drones = me + teammates that aren't already carrying
        drones = {self.identifier: np.asarray(self.estimated_pose.position)}
        for tid, info in self.team.items():
            if not info.get("carrying"):
                drones[tid] = np.asarray(info["pos"])

        assignment = _greedy_match(drones, free_targets)
        return assignment.get(self.identifier)

    def _is_blacklisted(self, pt):
        return any(self.tick - bt < 450 and np.linalg.norm(pt - bp) < 60
                   for bp, bt in self._blacklist)

    def _blacklist_target(self, pt):
        self._blacklist.append((np.asarray(pt, dtype=float), self.tick))
        if len(self._blacklist) > 30:
            self._blacklist.pop(0)

    def choose_frontier(self):
        """Pick one frontier blob to head for. We deliberately favour blobs that
        are FAR and BIG - that's what spreads the swarm out and racks up
        coverage fastest. Skips blobs a closer teammate already owns, skips ones
        sitting in a wall, and only commits to something A* can actually reach
        (inaccessible ones get blacklisted, not chased)."""
        cents = self.grid.frontier_targets()
        if not cents:
            return None
        pos = self.estimated_pose.position

        scored = []
        for pt, area in cents:
            if self._is_blacklisted(pt):
                continue
            if not self.grid.is_free_world(pt):
                continue                       # centroid landed in a wall, skip
            my_d = np.linalg.norm(pt - pos)
            if my_d < 40:
                continue                       # too close to bother
            taken = False
            for tid, info in self.team.items():
                if tid == self.identifier:
                    continue
                et = info.get("explore")
                if et is None:
                    continue
                et = np.asarray(et)
                if (np.linalg.norm(et - pt) < 150
                        and np.linalg.norm(np.asarray(info["pos"]) - pt) < my_d):
                    taken = True               # a nearer drone has this blob
                    break
            if taken:
                continue
            # bigger blob (more unknown to chew through) AND farther = better
            score = my_d + 6.0 * area
            scored.append((score, pt))

        if not scored:
            # everything claimed/blacklisted -> just grab the farthest centroid
            cents.sort(key=lambda c: -np.linalg.norm(c[0] - pos))
            return cents[0][0]

        scored.sort(key=lambda s: -s[0])       # best (far + big) first
        for _, pt in scored[:3]:               # only A*-check the top few (it's not free)
            if self.grid.plan_path(pos, pt) is not None:
                return pt
            self._blacklist_target(pt)         # can't reach it, stop considering it
        return None                            # nothing reachable right now, retry later

    # ================================================================== #
    #  navigation
    # ================================================================== #
    def steer_towards(self, goal):
        pos = self.estimated_pose.position
        o = self.estimated_pose.orientation
        dx = goal[0] - pos[0]
        dy = goal[1] - pos[1]
        desired = math.atan2(dy, dx)
        diff = normalize_angle(desired - o)

        # Holonomic-ish: the drone can strafe, so move *directly* at the goal
        # (forward + lateral in the body frame) instead of turning to face it
        # first. We only rotate gently to keep the nose pointed along travel,
        # which keeps the lidar looking where we're going. Way smoother and it
        # stops clipping walls on every little heading change.
        cmd = {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}
        cmd["forward"] = clamp(math.cos(diff), -1.0, 1.0)
        cmd["lateral"] = clamp(math.sin(diff), -1.0, 1.0)
        cmd["rotation"] = clamp(1.2 * diff, -1.0, 1.0)
        return cmd

    def navigate_to(self, goal):
        goal = np.asarray(goal, dtype=float)
        pos = self.estimated_pose.position

        need_replan = False
        if not self.path:
            need_replan = True
        elif self.path_goal is None or np.linalg.norm(goal - self.path_goal) > 40:
            need_replan = True
        elif (self.tick + self.identifier) % REPLAN_EVERY == 0:
            # stagger by id so all 10 drones don't run A* on the same step
            need_replan = True

        if need_replan:
            p = self.grid.plan_path(pos, goal)
            self.path = p if p else []
            self.path_goal = goal
            self.last_replan = self.tick
            # print("drone", self.identifier, "replanned, len", len(self.path))

        if not self.path:
            # A* gave up (goal unreachable for now). nose towards it, but count
            # it so the caller can give up on this goal eventually.
            self.no_path_steps += 1
            return self.steer_towards(goal)

        self.no_path_steps = 0
        # eat waypoints we've already reached
        while self.path and np.linalg.norm(pos - self.path[0]) < 20:
            self.path.pop(0)
        if not self.path:
            return self.steer_towards(goal)

        return self.steer_towards(self.path[0])

    def reactive_avoid(self, command):
        """last line of defence so we don't grind along walls / into each
        other. Only kicks in when something is really close."""
        vals = self.lidar_values()
        if vals is None:
            return command
        angles = self.lidar_rays_angles()
        idx = int(np.argmin(vals))
        min_d = vals[idx]

        # Balance: firm enough to NOT grind walls to death, but it must never
        # fully stop or clear the path (that caused the carrying-drone deadlock).
        # So: ease off near walls, and when close do a firm SIDESTEP away while
        # still creeping forward. No path clearing, no hard stop.
        if min_d < 28:
            command["forward"] = min(command["forward"], 0.4)
        if min_d < 16:
            a = angles[idx]
            command["lateral"] = clamp(command["lateral"] - _sign(a) * 0.7, -1.0, 1.0)
            command["forward"] = min(command["forward"], 0.15)   # creep, don't stop
        return command

    # ================================================================== #
    #  semantic docking (the precise last-meter stuff)
    # ================================================================== #
    def _semantic_command(self, mode):
        """mode = 'wounded' or 'rescue'.
        returns (found, command, is_near, world_pos_of_target_or_None)."""
        cmd = {"forward": 0.4, "lateral": 0.0, "rotation": 0.0, "grasper": 0}

        if mode == "wounded":
            cands = [(a, di) for (a, di, gr) in self._sem_wounded if not gr]
            if not cands:
                return False, cmd, False, None
            # same scoring trick as example_semantic_sensor: prefer straight
            # ahead and close
            best = min(cands, key=lambda c: c[0] * c[0] + c[1] * c[1] / 1e5)
            angle, dist = best
            near = dist < 25
            pos = self.estimated_pose.position
            o = self.estimated_pose.orientation
            chosen = np.array([pos[0] + dist * math.cos(o + angle),
                               pos[1] + dist * math.sin(o + angle)])
        else:
            if not self._sem_rescue:
                return False, cmd, False, None
            angle = circular_mean(np.array([a for (a, _) in self._sem_rescue]))
            dist = min(di for (_, di) in self._sem_rescue)
            near = dist < 30
            chosen = None

        rot = clamp(2.0 * angle, -1.0, 1.0)
        cmd["rotation"] = rot
        if abs(rot) >= 1.0:
            cmd["forward"] = 0.15
        # NB: no slow-down on the final approach to a wounded - the grasper
        # catches on contact at any speed, and easing off just let a *moving*
        # wounded stroll away before we touched it. Drive in at full closing speed.
        return True, cmd, near, chosen

    def _avoid_drones(self, command):
        """Soft sideways nudge away from a teammate that's getting close - the
        semantic sensor sees other drones, so use it to keep our distance and
        cut down on the drone-on-drone collisions (which cost health)."""
        # immediate semantic-based separation from any nearby drone
        if self._sem_drones:
            angle, dist = min(self._sem_drones, key=lambda c: c[1])
            if dist < 45:
                push = (45.0 - dist) / 45.0
                command["lateral"] = clamp(command["lateral"] - _sign(angle) * 0.8 * push,
                                           -1.0, 1.0)
                command["forward"] = min(command["forward"], 0.4)

        # RIGHT OF WAY: if a teammate carrying a wounded is right next to us and
        # we're empty-handed, step firmly aside and slow down so they can get
        # through to the rescue centre instead of everyone jamming up.
        if len(self.grasped_wounded_persons()) == 0 and self.team:
            pos = self.estimated_pose.position
            o = self.estimated_pose.orientation
            for tid, info in self.team.items():
                if tid == self.identifier or not info.get("carrying"):
                    continue
                dv = np.asarray(info["pos"], dtype=float) - pos
                if np.linalg.norm(dv) < 70:
                    rel = normalize_angle(math.atan2(dv[1], dv[0]) - o)
                    command["lateral"] = clamp(command["lateral"] - _sign(rel) * 0.9,
                                               -1.0, 1.0)
                    command["forward"] = min(command["forward"], 0.2)
                    break
        return command

    def _should_i_grab(self, w):
        """Don't pile onto a wounded a teammate is clearly closer to. Stops two
        drones diving for the same person."""
        if w is None:
            return False
        # if it's (roughly) the one we were assigned, always go
        if self.target is not None and np.linalg.norm(w - self.target) < 80:
            return True
        my_d = np.linalg.norm(self.estimated_pose.position - w)
        for tid, info in self.team.items():
            if tid == self.identifier or info.get("carrying"):
                continue
            if np.linalg.norm(np.asarray(info["pos"]) - w) < my_d - 8:
                return False        # someone else is closer, let them have it
        return True

    # ================================================================== #
    #  main loop
    # ================================================================== #
    def control(self) -> CommandsDict:
        self.tick += 1
        self._release_now = False        # reset each step; set only at the rescue center

        # --- localisation ------------------------------------------------
        gps = self.measured_gps_position()
        compass = self.measured_compass_angle()
        odom = self.odometer_values()
        self.estimated_pose = self.tracker.update(gps, compass, odom)
        if self.home is None and gps is not None:
            self.home = np.asarray(self.estimated_pose.position).copy()

        # --- mapping + sensing ------------------------------------------
        self.grid.update_grid(self.estimated_pose)
        self.grid.danger_world = self.danger_zones      # let the planner avoid kill zones
        self.scan_semantic()
        self._ingest_messages()

        carrying = len(self.grasped_wounded_persons()) > 0

        # --- pinned-drone detector -------------------------------------
        # if we keep trying to reach a target but aren't actually moving, we're
        # wedged (e.g. locked onto a wounded behind a wall). Blacklist whatever
        # we're chasing and break free, otherwise the drone spins there forever.
        pos = self.estimated_pose.position
        if self._progress_pos is None:
            self._progress_pos = np.asarray(pos).copy()
        # only count it as progress if we actually get 35px from where we were -
        # a drone wedged against a wall jitters ~30px and would never reset
        if np.linalg.norm(pos - self._progress_pos) > 35:
            self._progress_pos = np.asarray(pos).copy()
            self._stuck = 0
        else:
            self._stuck += 1
        if self._stuck > 90:
            self._log("STUCK_BREAKFREE")     # log what we were pinned on before clearing
            if not carrying:
                # free to give up on whatever we were chasing and go elsewhere
                if self.target is not None:
                    self._blacklist_target(self.target)
                if self.explore_target is not None:
                    self._blacklist_target(self.explore_target)
                self.target = None
                self.explore_target = None
                self.grab_lock = 0
            # carrying drones must still reach the rescue centre, so we DON'T
            # reverse them (that just dragged the wounded backwards and thrashed).
            # Just force a fresh plan and let them keep pushing toward the goal.
            self.path = []
            self._stuck = 0

        # how close are we to the end of the mission? (whichever limit binds)
        frac = max(self.elapsed_timestep / self.max_timestep,
                   self.elapsed_walltime / self.max_walltime)
        endgame = frac > 0.88

        # --- decide what state we're in ---------------------------------
        if carrying:
            # always worth finishing a delivery (rescue is half the score, and
            # the rescue center is right by the return area anyway)
            self.state = self.St.RETURN
            self.grab_lock = 0
        elif self.grab_lock > 0:
            # GRAB HYSTERESIS: we recently locked onto a close wounded. Stay
            # committed for a few steps so a moving target or a flickering
            # allocation can't make us bail right at the moment of contact
            # (this was why the single drone sat ON the wounded but never grabbed).
            self.grab_lock -= 1
            self.state = self.St.GO_GRAB
            if self.grab_target is not None:
                self.target = self.grab_target
        elif endgame:
            # time's almost up: park in the return area so our health counts
            self.state = self.St.GO_HOME
        else:
            if self.state in (self.St.RETURN, self.St.GO_HOME):
                self.state = self.St.SEARCH
                self.path = []
            tgt = self.allocate_target()
            if tgt is None and self.known_wounded:
                # nobody assigned us but wounded remain -> be a backup on the
                # nearest one, but only if it's reasonably close (and not one we
                # gave up on), otherwise we'd pile the swarm onto one victim
                pos = self.estimated_pose.position
                cand = [w for w in self.known_wounded if not self._is_blacklisted(w)]
                if cand:
                    nearest = min(cand, key=lambda w: np.linalg.norm(w - pos))
                    if np.linalg.norm(nearest - pos) < 350:
                        tgt = nearest
            self.target = tgt
            self.state = self.St.GO_GRAB if tgt is not None else self.St.SEARCH

        # ghost target: we're right on top of where a wounded should be but the
        # semantic sees nothing -> it's gone (already rescued), forget it.
        # (Skip while a grab is locked in - we trust the lock there.)
        if self.target is not None and self.grab_lock == 0:
            ungrasped_now = [1 for (_, _, gr) in self._sem_wounded if not gr]
            if (np.linalg.norm(self.estimated_pose.position - self.target) < 50
                    and not ungrasped_now):
                self.forget_wounded(self.target)
                self.target = None
                self.state = self.St.SEARCH

        # --- act ---------------------------------------------------------
        command = {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}
        use_reactive = True

        if self.state == self.St.RETURN:
            found_rc, cmd_sem, near, _ = self._semantic_command("rescue")
            if found_rc:
                command = cmd_sem
                use_reactive = False
                if near:
                    command["forward"] = 0.0
                    command["rotation"] = -1.0   # little spin so we tap the wall
                    self._release_now = True     # THE one deliberate drop, at the rescue center
                command["grasper"] = 0 if near else 1
            else:
                goal = self.rescue_center_pos if self.rescue_center_pos is not None else self.home
                if goal is None:
                    goal = np.zeros(2)          # last resort, head to the middle
                command = self.navigate_to(goal)
                command["grasper"] = 1

        elif self.state == self.St.GO_GRAB:
            found_w, cmd_sem, near, wpos = self._semantic_command("wounded")
            # nearest ungrasped wounded actually in view
            seen = [di for (_, di, gr) in self._sem_wounded if not gr]
            wounded_close = bool(seen) and min(seen) < 60

            if found_w and (wounded_close or self._should_i_grab(wpos)):
                # CLOSE = just take it. The de-confliction is only for deciding
                # who drives over from far away; once we're on top of an
                # ungrasped wounded we COMMIT and grab (grasper held at 1, drive
                # in, the grasper catches on contact). Otherwise everyone keeps
                # politely deferring and nobody ever closes the deal.
                command = cmd_sem
                command["grasper"] = 1
                use_reactive = False
                if wounded_close:
                    # lock the grab in for a few steps (hysteresis) so we don't
                    # lose a moving wounded the instant the state machine wobbles
                    self.grab_lock = 20
                    self.grab_target = wpos
            else:
                # nothing in sight, or it's not ours to fetch -> drive the planned
                # path to our assigned victim.
                command = self.navigate_to(self.target)
                # KEEP THE GRASPER CLOSED IF A GRAB IS LOCKED IN. The instant we
                # grab a wounded it goes transparent to our own sensor (found_w
                # flips False) and we land here - opening the grasper would drop
                # it immediately, before `carrying` can switch us to RETURN. That
                # bug had drones grabbing and dropping the same wounded forever.
                command["grasper"] = 1 if self.grab_lock > 0 else 0

        elif self.state == self.St.GO_HOME:
            # park in the return area for the health score. IMPORTANT: keep the
            # reactive + drone-avoidance layers ON (we do NOT zero use_reactive) -
            # otherwise all 10 drones pile into the little return area and grind
            # each other to death, which is exactly what was killing them.
            found_rc, cmd_sem, near_rc, _ = self._semantic_command("rescue")
            if self.is_inside_return_area:
                # we're home: sit still, but avoidance still nudges us apart
                command = {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}
            elif found_rc:
                # steer by the rescue center we can actually see - works even when
                # GPS/odometry have drifted (the return area is right next to it)
                command = cmd_sem
            else:
                goal = self.home
                if goal is None:
                    goal = self.rescue_center_pos if self.rescue_center_pos is not None else np.zeros(2)
                # fan out by id so we don't all aim at the exact same point
                ang = self.identifier * (2.0 * math.pi / 10.0)
                goal = np.asarray(goal, dtype=float) + 45.0 * np.array([math.cos(ang), math.sin(ang)])
                command = self.navigate_to(goal)
            command["grasper"] = 0

        else:  # SEARCH
            reached = (self.explore_target is not None
                       and np.linalg.norm(self.estimated_pose.position - self.explore_target) < EXPLORE_REACHED)
            stale = self.tick - self.explore_set_tick > 200
            stuck = self.no_path_steps > 12
            want_pick = self.explore_target is None or reached or stale or stuck
            # cooldown so a spell of 'nothing reachable' doesn't redo A* every step
            if want_pick and self.tick - self.explore_set_tick >= 8:
                if stuck and self.explore_target is not None:
                    self._blacklist_target(self.explore_target)   # give up on it for a while
                self.explore_target = self.choose_frontier()
                self.explore_set_tick = self.tick
                self.no_path_steps = 0
                self.path = []
            if self.explore_target is not None:
                command = self.navigate_to(self.explore_target)
            else:
                # genuinely nothing to explore - drift forward with a slow turn
                command = {"forward": 0.4, "lateral": 0.0, "rotation": 0.3, "grasper": 0}
            command["grasper"] = 0

        if os.environ.get("DRONE_DIAG") == "1" and self.identifier == 0 and self.tick == 1200:
            blocked = self.grid._compute_blocked(inflate=2)
            pos = self.estimated_pose.position
            rc = self.rescue_center_pos
            path = self.grid.plan_path(pos, rc) if rc is not None else None
            H, W = self.grid.grid.shape
            img = np.full((W, H, 3), 230, np.uint8)
            img[blocked.T > 0] = (30, 30, 30)               # inflated walls = dark
            if path:
                for wp in path:
                    gx, gy = self.grid._conv_world_to_grid(wp[0], wp[1])
                    cv2.circle(img, (int(gy), int(gx)), 1, (255, 120, 0), -1)  # path = blue
            dgx, dgy = self.grid._conv_world_to_grid(pos[0], pos[1])
            cv2.circle(img, (int(dgy), int(dgx)), 4, (0, 200, 0), -1)          # drone = green
            if rc is not None:
                rgx, rgy = self.grid._conv_world_to_grid(rc[0], rc[1])
                cv2.circle(img, (int(rgy), int(rgx)), 4, (0, 0, 255), -1)      # rescue = red
            cv2.imwrite("/tmp/scrub/rescue_path.png", img)
            print(f"DBG t=1200 carrying={len(self.grasped_wounded_persons())} "
                  f"pos=({pos[0]:.0f},{pos[1]:.0f}) rc={rc} "
                  f"path_to_rescue={len(path) if path else None}", flush=True)

        if os.environ.get("DRONE_DIAG") == "1" and self.identifier == 0 and self.tick % 300 == 0:
            fr = self.grid.frontier_targets()
            pos = self.estimated_pose.position
            reach = sum(1 for pt, _ in fr[:8] if self.grid.plan_path(pos, pt) is not None)
            print(f"DBG t={self.tick} pos=({pos[0]:.0f},{pos[1]:.0f}) st={self.state.name} "
                  f"frontiers={len(fr)} reachable={reach} wounded={len(self.known_wounded)} "
                  f"explore_tgt={None if self.explore_target is None else '(' + f'{self.explore_target[0]:.0f},{self.explore_target[1]:.0f}' + ')'} "
                  f"path={len(self.path)}", flush=True)

        # keep clear of teammates ALWAYS (even while homing on a wounded or
        # docking) - crowding the wounded / rescue center was draining health.
        # Wall avoidance stays gated so it doesn't fight the final approach.
        command = self._avoid_drones(command)
        if use_reactive:
            command = self.reactive_avoid(command)

        # RELEASE GUARD: hold the grasper shut whenever we're carrying or have a
        # grab locked in, no matter which movement branch ran. The only place
        # allowed to open it is the deliberate drop at the rescue center
        # (_release_now). This kills the grab-then-instantly-drop loop.
        if not self._release_now and (self.grab_lock > 0
                                      or len(self.grasped_wounded_persons()) > 0):
            command["grasper"] = 1

        # debug: show drone 0's view of the shared map in a little cv2 window
        if DEBUG_DRAW and self.identifier == 0 and self.tick % 5 == 0:
            self.grid.display(self.grid.grid, self.estimated_pose,
                              title="drone 0 - occupancy (shared)")

        # ---- per-drone state log (DRONE_LOG=1) ----
        if LOG_ENABLED:
            carrying_now = len(self.grasped_wounded_persons()) > 0
            if self.tick == 1 and self.identifier == 0:
                _logwrite(f"# ROUND_START size_area={self.size_area} "
                          f"n_drones={len(self.team) + 1}")
            if self._prev_state is None:
                self._log("INIT")
            elif carrying_now and not self._prev_carrying:
                self._log("GRABBED")                       # secured a wounded
            elif (not carrying_now) and self._prev_carrying:
                self._log("DELIVERED")                     # dropped at rescue (a rescue!)
            elif self.state != self._prev_state:
                self._log(f"ENTER_{self.state.name}")      # state transition
            elif self.tick % LOG_SNAPSHOT_EVERY == 0:
                self._log("")                              # periodic snapshot
            self._prev_state = self.state
            self._prev_carrying = carrying_now

        return command

    # ================================================================== #
    #  debug overlay (drawn on the sim window by the GUI each frame)
    # ================================================================== #
    def draw_top_layer(self):
        if not DEBUG_DRAW or self._half_size_array is None:
            return
        hx, hy = float(self._half_size_array[0]), float(self._half_size_array[1])
        px = float(self.estimated_pose.position[0]) + hx
        py = float(self.estimated_pose.position[1]) + hy

        # colour-code by what the drone is currently doing
        if self.state == self.St.GO_GRAB:
            color, goal = (235, 60, 60), self.target            # red  = fetching a wounded
        elif self.state == self.St.RETURN:
            color, goal = (60, 150, 255), self.rescue_center_pos  # blue = carrying back
        elif self.state == self.St.GO_HOME:
            color, goal = (190, 190, 190), self.home            # grey = heading home
        else:
            color, goal = (0, 220, 220), self.explore_target    # cyan = exploring

        # the path we're following - thin (width 1) so 10 of them stay readable
        if self.path:
            prev = (px, py)
            for wp in self.path:
                cur = (float(wp[0]) + hx, float(wp[1]) + hy)
                arcade.draw_line(prev[0], prev[1], cur[0], cur[1], color, 1)
                prev = cur

        # small dot on the target point
        if goal is not None:
            arcade.draw_circle_filled(float(goal[0]) + hx, float(goal[1]) + hy, 5, color)

        # the swarm's shared belief of where the wounded are - drawn ONCE (by
        # drone 0) instead of 10x, to keep it uncluttered
        if self.identifier == 0:
            for w in self.known_wounded:
                arcade.draw_circle_filled(float(w[0]) + hx, float(w[1]) + hy, 5, (255, 165, 0))


# ---------------------------------------------------------------------- #
#  little free functions
# ---------------------------------------------------------------------- #
def _sign(x):
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0


def _greedy_match(drones, targets):
    """dumb global greedy assignment: keep grabbing the closest (drone,target)
    pair that's still free. deterministic given the same inputs, which matters
    because every drone computes this independently."""
    pairs = []
    for did, dp in drones.items():
        dp = np.asarray(dp)
        for ti, tp in enumerate(targets):
            pairs.append((float(np.linalg.norm(dp - tp)), did, ti))
    pairs.sort(key=lambda p: (p[0], p[1]))   # tie-break on id so it's stable

    result = {}
    used_targets = set()
    for _, did, ti in pairs:
        if did in result or ti in used_targets:
            continue
        result[did] = np.asarray(targets[ti], dtype=float)
        used_targets.add(ti)
    return result
