"""
Occupancy grid + a bit of path planning.

The grid itself is basically the one from examples/example_mapping.py (log-odds,
bayesian-ish update from the lidar) - no point reinventing that, it already
works. On top of it I bolted:

    * merge()        -> fold another drone's grid into ours so the swarm shares
                        one picture of the world
    * find_frontier  -> where the "known free / unknown" boundary is, that's
                        where we want to send drones to explore
    * plan_path      -> plain A* on the grid, with the walls fattened up a bit
                        so we don't clip corners

Convention (same as the example): cells go negative = free, positive = wall.
0 = never seen it.
"""

import heapq
import math

import cv2
import numpy as np

from swarm_rescue.simulation.utils.grid import Grid
from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR


# log-odds tuning, copied/tweaked from the mapping example
EVERY_N = 3
# how far short of a wall hit we stop marking free space. smaller = the 'unknown'
# sliver hugging each wall is thinner, which means frontiers stay clean without
# having to erode away whole maze corridors. (was 40, which left a fat 5-cell
# sliver that forced an aggressive filter that then killed maze exploration.)
LIDAR_DIST_CLIP = 20.0
EMPTY_ZONE_VALUE = -0.602
OBSTACLE_ZONE_VALUE = 2.0
FREE_ZONE_VALUE = -4.0
THRESHOLD_MIN = -40
THRESHOLD_MAX = 40

# above this a cell counts as a wall for the planner
WALL_LOGODDS = 1.5

# an 'unknown' pocket must have at least this many cells to be worth exploring -
# bigger than the thin lidar slivers hugging walls, smaller than any real
# room/corridor. this is what separates a real doorway from a fake sliver.
MIN_UNKNOWN_AREA = 50


class OccupancyGrid(Grid):
    def __init__(self, size_area_world, resolution, lidar):
        super().__init__(size_area_world=size_area_world, resolution=resolution)

        self.size_area_world = size_area_world
        self.resolution = resolution
        self.lidar = lidar

        self.x_max_grid = int(self.size_area_world[0] / self.resolution + 0.5)
        self.y_max_grid = int(self.size_area_world[1] / self.resolution + 0.5)

        self.grid = np.zeros((self.x_max_grid, self.y_max_grid))
        self.zoomed_grid = np.empty((self.x_max_grid, self.y_max_grid))

        # cache for the inflated obstacle map used by A* (rebuilt on demand,
        # invalidated whenever the grid actually changes)
        self._blocked = None
        self._blocked_inflate = None

        # suspected kill zones (world coords), stamped as no-go for the planner
        self.danger_world = []

    # ------------------------------------------------------------------ #
    #  sensor update  (this part is straight from the example)
    # ------------------------------------------------------------------ #
    def update_grid(self, pose: Pose):
        lidar_dist = self.lidar.get_sensor_values()
        if lidar_dist is None:
            return
        lidar_dist = lidar_dist[::EVERY_N].copy()
        lidar_angles = self.lidar.ray_angles[::EVERY_N].copy()

        cos_rays = np.cos(lidar_angles + pose.orientation)
        sin_rays = np.sin(lidar_angles + pose.orientation)

        max_range = MAX_RANGE_LIDAR_SENSOR * 0.9

        # free space along each ray (stop a bit short, lidar is noisy)
        lidar_dist_empty = np.maximum(lidar_dist - LIDAR_DIST_CLIP, 0.0)
        lidar_dist_empty_clip = np.minimum(lidar_dist_empty, max_range)
        pts_x = pose.position[0] + lidar_dist_empty_clip * cos_rays
        pts_y = pose.position[1] + lidar_dist_empty_clip * sin_rays
        for pt_x, pt_y in zip(pts_x, pts_y):
            self.add_value_along_line(pose.position[0], pose.position[1],
                                      pt_x, pt_y, EMPTY_ZONE_VALUE)

        # the actual hits = walls
        collide = lidar_dist < max_range
        pts_x = pose.position[0] + lidar_dist * cos_rays
        pts_y = pose.position[1] + lidar_dist * sin_rays
        self.add_points(pts_x[collide], pts_y[collide], OBSTACLE_ZONE_VALUE)

        # we are obviously standing on free space
        self.add_points(pose.position[0], pose.position[1], FREE_ZONE_VALUE)

        self.grid = np.clip(self.grid, THRESHOLD_MIN, THRESHOLD_MAX)
        self._blocked = None   # map changed, the inflated cache is stale now

    # ------------------------------------------------------------------ #
    #  swarm sharing
    # ------------------------------------------------------------------ #
    def merge(self, other_grid):
        """Fold another drone's grid into ours. Just sum the log-odds and
        re-clip - two independent observations reinforcing each other is
        exactly what we want. (yes this can double count a little if a map
        bounces around the swarm, the clip keeps it bounded though.)"""
        if other_grid is None or other_grid.shape != self.grid.shape:
            return
        self.grid = np.clip(self.grid + other_grid, THRESHOLD_MIN, THRESHOLD_MAX)
        self._blocked = None

    # ------------------------------------------------------------------ #
    #  planning helpers
    # ------------------------------------------------------------------ #
    def _compute_blocked(self, inflate=3):
        # cheap memo: within a single sim step the grid doesn't change between
        # the (possibly several) plan_path calls, so don't redo the dilate
        if self._blocked is not None and self._blocked_inflate == inflate:
            return self._blocked
        wall = (self.grid > WALL_LOGODDS).astype(np.uint8)
        if inflate > 0:
            k = 2 * inflate + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            wall = cv2.dilate(wall, kernel)
        # stamp suspected kill zones as solid no-go circles
        for pt in self.danger_world:
            gx, gy = self._conv_world_to_grid(pt[0], pt[1])
            if 0 <= gx < self.x_max_grid and 0 <= gy < self.y_max_grid:
                r = int(60 / self.resolution)
                cv2.circle(wall, (int(gy), int(gx)), r, 1, -1)  # cv2 is (col,row)
        self._blocked = wall
        self._blocked_inflate = inflate
        return wall

    def _nearest_free(self, gx, gy, blocked, max_r=20):
        """closest cell to (gx,gy) that isn't a (fattened) wall. used to nudge
        a goal out of a wall so A* has something to aim at."""
        nx, ny = self.x_max_grid, self.y_max_grid
        for r in range(1, max_r):
            x0, x1 = max(0, gx - r), min(nx - 1, gx + r)
            y0, y1 = max(0, gy - r), min(ny - 1, gy + r)
            for a in range(x0, x1 + 1):
                for b in range(y0, y1 + 1):
                    if not blocked[a, b]:
                        return a, b
        return None

    def frontier_targets(self, min_area=2):
        """Cluster the free/unknown border into a handful of points (one per
        blob) instead of thousands of raw cells - way cheaper to reason about
        and gives the drones proper 'go over there' goals."""
        free = self.grid < -2.0
        unknown = np.abs(self.grid) < 1.0

        # A real frontier is FREE space touching a LARGE pocket of unknown - i.e.
        # a doorway into an unexplored room/corridor. The fake ones (the thin
        # 'unknown' slivers the lidar leaves hugging every wall) lead into tiny
        # dead pockets. So: keep only unknown components big enough to be worth
        # visiting, then frontiers = free cells adjacent to those.
        # (Doorway frontiers are THIN, so we must NOT erode them away - the size
        # of the region BEHIND the opening is what tells a door from a sliver.)
        num_u, lab_u, stats_u, _ = cv2.connectedComponentsWithStats(
            unknown.astype(np.uint8), connectivity=8)
        big_unknown = np.zeros_like(unknown, dtype=np.uint8)
        for i in range(1, num_u):
            if stats_u[i, cv2.CC_STAT_AREA] >= MIN_UNKNOWN_AREA:
                big_unknown[lab_u == i] = 1

        grown = cv2.dilate(big_unknown, np.ones((3, 3), np.uint8))
        frontier = np.logical_and(free, grown > 0).astype(np.uint8)

        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            frontier, connectivity=8)

        out = []
        for i in range(1, num):           # 0 is the background
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            # cv2 centroid is (col, row); our grid is indexed [x=row, y=col]
            gy = centroids[i][0]
            gx = centroids[i][1]
            wx, wy = self._conv_grid_to_world(gx, gy)
            out.append((np.array([wx, wy]), int(stats[i, cv2.CC_STAT_AREA])))
        return out

    def plan_path(self, start_world, goal_world, inflate=3):
        """A* from start to goal (both in world coords). Returns a list of
        world waypoints, or None if it couldn't get there. Unknown cells are
        treated as walkable so we're willing to push into the dark."""
        blocked = self._compute_blocked(inflate=inflate)
        nx, ny = self.x_max_grid, self.y_max_grid

        sx, sy = self._conv_world_to_grid(start_world[0], start_world[1])
        gx, gy = self._conv_world_to_grid(goal_world[0], goal_world[1])
        if not (0 <= gx < nx and 0 <= gy < ny):
            return None
        sx = int(min(max(sx, 0), nx - 1)); sy = int(min(max(sy, 0), ny - 1))
        gx = int(gx); gy = int(gy)

        # if the goal sits inside a (fattened) wall, slide it onto the nearest
        # cell we can actually stand on. otherwise A* permanently fails for any
        # wounded tucked up against a wall, and the drone just stares at it.
        if blocked[gx, gy]:
            relocated = self._nearest_free(gx, gy, blocked)
            if relocated is None:
                return None
            gx, gy = relocated

        SQRT2 = math.sqrt(2.0)
        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2)]

        open_heap = [(0.0, (sx, sy))]
        came_from = {}
        g_cost = {(sx, sy): 0.0}
        W = 1.3            # weighted A* - slightly greedy, noticeably faster

        found = False
        expansions = 0
        MAX_EXP = 16000    # don't let one drone hog the whole timestep
        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == (gx, gy):
                found = True
                break
            expansions += 1
            if expansions > MAX_EXP:
                break
            cx, cy = cur
            cur_blocked = blocked[cx, cy]
            for dx, dy, step in nbrs:
                a, b = cx + dx, cy + dy
                if a < 0 or a >= nx or b < 0 or b >= ny:
                    continue
                # only allowed to step onto a wall cell if we're already stuck
                # in one (lets a drone wriggle out of an inflated corner)
                if blocked[a, b] and not cur_blocked:
                    continue
                # don't let a diagonal squeeze through the corner of two walls -
                # that's what produced paths that visibly clip through walls
                if dx != 0 and dy != 0 and not cur_blocked:
                    if blocked[cx + dx, cy] and blocked[cx, cy + dy]:
                        continue
                ng = g_cost[cur] + step
                if (a, b) not in g_cost or ng < g_cost[(a, b)]:
                    g_cost[(a, b)] = ng
                    h = math.hypot(a - gx, b - gy)
                    heapq.heappush(open_heap, (ng + W * h, (a, b)))
                    came_from[(a, b)] = cur

        if not found:
            return None

        # walk back
        path = [(gx, gy)]
        node = (gx, gy)
        while node != (sx, sy):
            node = came_from[node]
            path.append(node)
        path.reverse()

        # thin it out a bit (every ~3 cells), no need for every single cell
        waypoints = []
        for i, (cx, cy) in enumerate(path):
            if i % 3 == 0 or i == len(path) - 1:
                wx, wy = self._conv_grid_to_world(cx, cy)
                waypoints.append(np.array([wx, wy]))
        return waypoints

    def is_free_world(self, world_pt, inflate=1):
        """quick 'can I stand here' check, used to drop ghost targets etc."""
        gx, gy = self._conv_world_to_grid(world_pt[0], world_pt[1])
        if not (0 <= gx < self.x_max_grid and 0 <= gy < self.y_max_grid):
            return False
        return self.grid[gx, gy] <= WALL_LOGODDS
