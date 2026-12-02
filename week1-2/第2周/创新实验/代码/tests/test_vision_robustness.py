"""Week-two perception failure contracts; no simulator object truth is available here."""
import cv2
import numpy as np
import pytest
from course.vision import color_center, detect


RGB = {'yellow': (255, 255, 0), 'blue': (0, 0, 255)}


def blank():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


@pytest.mark.parametrize('color', ['yellow', 'blue'])
def test_missing_target_and_isolated_noise_are_invalid(color):
    image = blank()
    assert color_center(hsv(image), color) is None
    image[50:53, 60:63] = RGB[color]
    assert color_center(hsv(image), color) is None


@pytest.mark.parametrize('color', ['yellow', 'blue'])
def test_noise_and_wrong_color_do_not_displace_the_target(color):
    image = blank()
    image[200:220, 300:320] = RGB[color]
    image[50:53, 60:63] = RGB[color]
    image[100:130, 100:130] = RGB['blue' if color == 'yellow' else 'yellow']
    before = hsv(image)
    snapshot = before.copy()
    assert np.allclose(color_center(before, color), (309.5, 209.5))
    assert np.array_equal(before, snapshot)


@pytest.mark.parametrize('color', ['yellow', 'blue'])
def test_two_plausible_regions_are_ambiguous_even_with_different_sizes(color):
    image = blank()
    image[200:220, 300:320] = RGB[color]
    image[100:130, 100:130] = RGB[color]
    assert color_center(hsv(image), color) is None


@pytest.mark.parametrize('color', ['yellow', 'blue'])
@pytest.mark.parametrize('shape', ['sliver', 'hollow', 'border', 'oversized'])
def test_implausible_or_clipped_regions_are_rejected(color, shape):
    image = blank()
    if shape == 'sliver':
        image[100:105, 100:140] = RGB[color]
    elif shape == 'hollow':
        image[100:130, 100:130] = RGB[color]
        image[104:126, 104:126] = 0
    elif shape == 'border':
        image[100:120, 0:20] = RGB[color]
    else:
        image[50:250, 50:250] = RGB[color]
    assert color_center(hsv(image), color) is None


@pytest.mark.parametrize('value', [None, np.zeros((10, 10), np.uint8),
                                   np.zeros((0, 10, 3), np.uint8),
                                   np.zeros((10, 10, 4), np.uint8),
                                   np.zeros((10, 10, 3), float)])
def test_invalid_image_contract_returns_none(value):
    assert color_center(value, 'yellow') is None


def test_unknown_color_and_nonopencv_hue():
    with pytest.raises(ValueError, match='yellow or blue'):
        color_center(hsv(blank()), 'green')
    invalid = np.full((20, 20, 3), 255, dtype=np.uint8)
    assert color_center(invalid, 'yellow') is None


def test_lost_blue_invalidates_the_complete_detection():
    image = blank()
    image[200:220, 300:320] = RGB['yellow']
    calibration = dict(position=np.array([.46, 0, 1.2]), rotation=np.eye(3),
                       fovy=42, width=640, height=480)
    detection = detect(image, calibration, timestamp=1.25)
    assert not detection.valid
    assert detection.targets == {}
    assert detection.reason.startswith('blue:')
