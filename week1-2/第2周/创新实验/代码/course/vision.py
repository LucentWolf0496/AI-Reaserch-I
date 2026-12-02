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
    source: str = 'rgb_hsv_topface_ray_plane_v2'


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
MIN_REGION_ASPECT = .82
MAX_REGION_ASPECT = 1 / MIN_REGION_ASPECT


def _value_floor(hsv):
    """Estimate global exposure from a sparse grid of neutral table pixels."""
    grid = hsv[::16, ::16]
    neutral = grid[:, :, 2][grid[:, :, 1] < 40]
    if neutral.size < max(8, grid.shape[0] * grid.shape[1] // 4):
        return 80
    # The upper quartile ignores the dark surroundings of the bright tabletop.
    k = 3 * len(neutral) // 4
    reference = int(np.partition(neutral, k)[k])
    if reference < 32:  # Too little reliable reference light (e.g. a black canvas).
        return 80
    return max(32, round(80 * reference / 255))


def _yellow_top_center(values, component, full_center):
    """Refine a cube silhouette only if its brighter surface is a coherent square."""
    selected = values[component]
    # A bright core covering most of the silhouette is much stronger evidence
    # than a small reflection. Uniform faces already have the correct centroid.
    bright = component & (values >= .94 * np.percentile(selected, 85))
    n = int(np.count_nonzero(bright))
    if not .68 * selected.size <= n < selected.size:
        return full_center
    y, x = np.nonzero(bright)
    w, h = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    if n < .90 * w * h or min(w, h) < .82 * max(w, h):
        return full_center
    return (float(x.mean()), float(y.mean()))


def color_center(hsv, color):
    """Return the unique plausible color-region center (u, v), or None. The cube uses its top face when visible.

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

    return _center(hsv, color, _value_floor(hsv))


def _center(hsv, color, value_floor, expected_area=None):
    lower, upper = HSV_RANGES[color]
    mask = cv2.inRange(hsv, (lower[0], lower[1], value_floor), upper)
    # All pixels contribute to this bounding box, including distant distractors.
    # Only the expensive label image is cropped. Keep full-frame area/border tests.
    left, top, width, height = cv2.boundingRect(mask)
    if width * height < MIN_REGION_AREA:
        return None
    roi = mask[top:top + height, left:left + width]
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(roi, connectivity=8)
    rows, cols = mask.shape
    candidate = None
    for label in range(1, len(stats)):
        x, y, w, h, area = map(int, stats[label])
        if not MIN_REGION_AREA <= area <= rows * cols * MAX_REGION_FRACTION:
            continue
        x0, y0 = left + x, top + y
        if x0 == 0 or y0 == 0 or x0 + w == cols or y0 + h == rows:
            continue
        if not MIN_REGION_ASPECT <= w / h <= MAX_REGION_ASPECT or area < MIN_REGION_FILL * w * h:
            continue
        if candidate is not None:
            return None
        candidate = label
    if candidate is None:
        return None
    # Check physical scale after ambiguity rejection, never as a tie breaker.
    if expected_area is not None:
        area = int(stats[candidate, cv2.CC_STAT_AREA])
        if not .70 * expected_area <= area <= 1.80 * expected_area:
            return None
    u, v = centroids[candidate]
    if color == 'blue':
        return (float(u + left), float(v + top))
    x, y, w, h, _ = map(int, stats[candidate])
    values = hsv[top+y:top+y+h, left+x:left+x+w, 2]
    component = labels[y:y+h, x:x+w] == candidate
    u_face, v_face = _yellow_top_center(values, component, (u-x, v-y))
    return (float(left + x + u_face), float(top + y + v_face))


def detect(rgb, calibration, timestamp):
    targets = {}
    if rgb.shape != (calibration['height'], calibration['width'], 3) or rgb.dtype != np.uint8:
        return Detection({}, False, 'invalid RGB frame', timestamp)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value_floor = _value_floor(hsv)
    # The known 3/6 cm sides and calibrated overhead view give a position-free
    # estimate of the surface area in pixels. Only use this for a normal view.
    overhead = abs(float(calibration['rotation'][2, 2]) - 1.) < 1e-5
    focal = .5 * calibration['height'] / np.tan(np.deg2rad(calibration['fovy']) / 2)
    for color, plane, side in [('yellow', .03, .03), ('blue', .0004, .06)]:
        distance = calibration['position'][2] - plane
        expected_area = (focal * side / distance) ** 2 if overhead and distance > 0 else None
        uv = _center(hsv, color, value_floor, expected_area)
        if uv is None:
            return Detection({}, False, f'{color}: missing, ambiguous or occluded', timestamp)
        targets[color] = pixel_to_plane(uv, plane, calibration)
    return Detection(targets, True, '', timestamp)


