"""Behavior that protects the v2 exposure estimate, aim point and scale gate."""
import cv2
import numpy as np
import pytest
from course.vision import color_center, detect, pixel_to_plane


CAL = dict(position=np.array([.46, 0, 1.2]), rotation=np.eye(3), fovy=42, width=640, height=480)


def frame():
    image = np.full((480, 640, 3), 210, np.uint8)
    image[146:162, 209:225] = [240, 240, 0]
    image[144:146, 209:225] = [155, 155, 0]  # Same hue, darker side above the top face.
    image[210:241, 360:391] = [0, 0, 230]
    return image


@pytest.mark.parametrize('gain', [1., .22])
def test_relative_brightness_centers_the_cube_top(gain):
    rgb = (frame() * gain).astype(np.uint8)
    uv = (216.5, 153.5)
    assert color_center(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), 'yellow') == uv
    d = detect(rgb, CAL, 0.)
    assert d.valid
    np.testing.assert_allclose(d.targets['yellow'], pixel_to_plane(uv, .03, CAL))
    np.testing.assert_allclose(d.targets['blue'], pixel_to_plane((375, 225), .0004, CAL))


def test_distant_second_candidate_survives_the_crop_and_causes_rejection():
    rgb = frame()
    rgb[90:106, 450:466] = [240, 240, 0]
    assert not detect(rgb, CAL, 0.).valid


def test_missing_cube_replaced_by_undersized_square_rejected_by_physical_scale():
    rgb = frame()
    rgb[144:162, 209:225] = 210
    rgb[90:100, 450:460] = [240, 240, 0]
    assert color_center(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), 'yellow') == (454.5, 94.5)
    d = detect(rgb, CAL, 0.)
    assert not d.valid and not d.targets


def test_tiny_highlight_does_not_pull_centroid():
    rgb = frame()
    rgb[144:146, 209:225] = 210
    rgb[146:162, 209:225] = [160, 160, 0]
    rgb[147:150, 210:213] = [255, 255, 0]
    assert color_center(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), 'yellow') == (216.5, 153.5)
