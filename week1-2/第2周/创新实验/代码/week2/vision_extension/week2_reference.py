"""RGB-only segmentation. Does not import scene or MuJoCo."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Detection:
    targets: dict
    valid: bool
    reason: str
    timestamp: float
    source: str = 'rgb_hsv_ray_plane'


def pixel_to_plane(uv, height, calibration):
    c = calibration
    focal = .5 * c['height'] / np.tan(np.deg2rad(c['fovy']) / 2)
    u, v = uv
    ray = c['rotation'] @ np.array([(u - (c['width']-1)/2) / focal,
                                   -(v - (c['height']-1)/2) / focal, -1.])
    if abs(ray[2]) < 1e-8:
        raise ValueError('ray parallel to plane')
    scale = (height - c['position'][2]) / ray[2]
    if scale <= 0:
        raise ValueError('plane behind camera')
    return (c['position'] + scale * ray)[:2]


# OpenCV uint8 HSV uses hue 0..179, saturation/value 0..255.
# Fixed-camera teaching scene only; these are not general object-recognition rules.
HSV_RANGES = {
    'yellow': ((20, 100, 80), (40, 255, 255)),
    'blue': ((100, 100, 80), (140, 255, 255)),
}
MIN_REGION_AREA = 64
MAX_REGION_FRACTION = .02
MIN_REGION_FILL = .85
MIN_REGION_ASPECT = .75
MAX_REGION_ASPECT = 4 / 3


def color_center(hsv, color):
    """Return the unique plausible color-region centroid (u, v), or None.

    Require an HxWx3 uint8 OpenCV HSV image. Missing, clipped, implausible,
    or multiple eligible regions are invalid. Unsupported color names raise
    ValueError. Geometry gates assume this course's fixed overhead camera;
    partial occlusions that still look like squares cannot always be detected.
    """
    if color not in HSV_RANGES:
        raise ValueError('color must be yellow or blue')
    if (not isinstance(hsv, np.ndarray) or hsv.dtype != np.uint8 or
            hsv.ndim != 3 or hsv.shape[2] != 3 or
            hsv.shape[0] == 0 or hsv.shape[1] == 0):
        return None
    if np.any(hsv[:, :, 0] > 179):
        return None

    # 1. Keep saturated, sufficiently bright pixels of the requested hue.
    lower, upper = HSV_RANGES[color]
    mask = cv2.inRange(hsv, lower, upper)
    # 2. Group touching pixels; centroids are means of region pixel positions.
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = hsv.shape[:2]
    candidates = []
    for region, center in zip(stats[1:], centroids[1:]):  # Label 0 is background.
        x, y, w, h, area = (int(value) for value in region)
        # 3. Reject noise, implausibly large regions, clipped shapes, and slivers.
        if not MIN_REGION_AREA <= area <= height * width * MAX_REGION_FRACTION:
            continue
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        if not MIN_REGION_ASPECT <= w / h <= MAX_REGION_ASPECT:
            continue
        if area / (w * h) < MIN_REGION_FILL:
            continue
        candidates.append((float(center[0]), float(center[1])))

    # 4. A single-target scene must have one unambiguous eligible region.
    return candidates[0] if len(candidates) == 1 else None


def detect(rgb, calibration, timestamp):
    targets = {}
    if rgb.shape != (calibration['height'], calibration['width'], 3) or rgb.dtype != np.uint8:
        return Detection({}, False, 'invalid RGB frame', timestamp)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for color, plane in [('yellow', .03), ('blue', .0004)]:
        uv = color_center(hsv, color)
        if uv is None:
            return Detection({}, False, f'{color}: missing, ambiguous or occluded', timestamp)
        targets[color] = pixel_to_plane(uv, plane, calibration)
    return Detection(targets, True, '', timestamp)


