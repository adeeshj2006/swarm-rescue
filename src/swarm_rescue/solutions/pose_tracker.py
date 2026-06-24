"""
Small pose estimator.

GPS + compass are nice but they (a) are noisy and (b) just vanish inside the
no-gps zones. So instead of trusting them blindly we keep our own running
estimate: integrate the odometer every step (dead reckoning) and, whenever the
gps/compass actually give us something, nudge the estimate back towards them.

It's basically a poor man's complementary filter. Works well enough as long as
we don't stay blind for too long.
"""

import numpy as np

from swarm_rescue.simulation.utils.pose import Pose
from swarm_rescue.simulation.utils.utils import normalize_angle


# how hard we snap back to the gps/compass when they're available.
# higher = trust the sensor more (but jitter more, the gps noise is AR(1)).
K_POS = 0.25
K_ANGLE = 0.4


class PoseTracker:
    def __init__(self):
        self.pose = Pose(np.zeros(2), 0.0)
        self._has_fix = False          # got a real gps fix at least once
        self.blind_steps = 0           # how long since last gps fix

    def update(self, gps_pos, compass_angle, odom):
        # 1) dead reckon from the odometer.  odom = [dist, alpha, theta]
        if odom is not None:
            dist, alpha, dtheta = odom[0], odom[1], odom[2]
            o = self.pose.orientation
            self.pose.position = self.pose.position + dist * np.array(
                [np.cos(o + alpha), np.sin(o + alpha)])
            self.pose.orientation = normalize_angle(o + dtheta)

        # 2) correct with absolute sensors if we have them
        if gps_pos is not None:
            gps_pos = np.asarray(gps_pos, dtype=float)
            if not self._has_fix:
                # first real fix, just teleport the estimate onto it
                self.pose.position = gps_pos
                self._has_fix = True
            else:
                # just came back from a no-gps stretch? the dead-reckoned guess
                # has probably drifted, so re-anchor harder for the first frame
                k = 0.6 if self.blind_steps > 5 else K_POS
                self.pose.position = (1.0 - k) * self.pose.position + k * gps_pos
            self.blind_steps = 0
        else:
            self.blind_steps += 1

        if compass_angle is not None:
            d = normalize_angle(compass_angle - self.pose.orientation)
            self.pose.orientation = normalize_angle(self.pose.orientation + K_ANGLE * d)

        return self.pose

    @property
    def position(self):
        return self.pose.position

    @property
    def orientation(self):
        return self.pose.orientation
