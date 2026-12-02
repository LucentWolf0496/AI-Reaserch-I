"""Policies have no scene/model/data access; only measured end effector and detections."""
from collections import deque
from collections.abc import Mapping
from math import dist
from numbers import Real
import numpy as np


def direction(x, y):
    v = np.array([x, y], dtype=float)
    if not np.isfinite(v).all():
        raise ValueError('non-finite input')
    return v / max(1., np.linalg.norm(v))


class Hover:
    """Detect a stable one-second window of measured XY after 1 cm of motion."""

    WINDOW_SECONDS = 1.0
    ARM_DISTANCE = .01
    STABILITY_RADIUS = .005
    # Allow floating-point roundoff at inclusive time and distance boundaries.
    EPSILON = 1e-9

    def __init__(self, xy):
        self.history = deque()
        self.reset(xy)

    def reset(self, xy):
        self.history.clear()
        self.anchor = np.array(xy, dtype=float, copy=True)
        self.armed = False
        self.last_time = None

    def update(self, t, xy):
        """Return the mean measured XY on trigger, then require fresh motion."""
        try:
            if np.ndim(t) != 0:
                raise ValueError('time must be scalar')
            t = float(t)
            xy = np.asarray(xy, dtype=float)
        except (TypeError, ValueError, OverflowError):
            self.history.clear()
            return None
        if (not np.isfinite(t) or xy.shape != (2,) or not np.isfinite(xy).all()
                or (self.last_time is not None and t <= self.last_time)):
            self.history.clear()
            return None
        self.last_time = t

        if not self.armed:
            if np.linalg.norm(xy - self.anchor) < self.ARM_DISTANCE - self.EPSILON:
                return None
            self.armed = True
        self.history.append((t, xy.copy()))

        # Keep at most one point before the window to establish time coverage.
        # Only samples inside the window contribute to its mean and radius.
        cutoff = t - self.WINDOW_SECONDS
        while len(self.history) >= 2 and self.history[1][0] <= cutoff + self.EPSILON:
            self.history.popleft()
        if self.history[0][0] > cutoff + self.EPSILON:
            return None
        samples = [point for timestamp, point in self.history if timestamp >= cutoff - self.EPSILON]
        if len(samples) < 2:
            return None
        points = np.array(samples)
        center = points.mean(axis=0)
        if np.linalg.norm(points - center, axis=1).max() > self.STABILITY_RADIUS + self.EPSILON:
            return None

        self.reset(xy)
        self.last_time = t
        return center


def copilot_target(xy, stage, detections, radius):
    """Return a frozen RGB target when measured XY is within the selected radius."""
    if not isinstance(stage, str) or stage not in ('manual_pick', 'manual_place'):
        return None
    if not isinstance(radius, Real) or radius not in (.03, .05, .07):
        return None
    if not isinstance(detections, Mapping):
        return None

    color = 'yellow' if stage == 'manual_pick' else 'blue'
    try:
        actual = np.asarray(xy)
        target = np.asarray(detections.get(color))
    except (TypeError, ValueError, OverflowError):
        return None
    for point in (actual, target):
        if point.shape != (2,) or point.dtype.kind not in 'iuf' or not np.isfinite(point).all():
            return None

    # Preserve the inclusive boundary despite floating-point subtraction of XY.
    if dist(actual, target) <= radius + 1e-12:
        return target.astype(float, copy=True)
    return None
