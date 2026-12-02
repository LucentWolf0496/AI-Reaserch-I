"""Local student segmentation contracts. Real rendered validation is calibrate."""
import cv2
import numpy as np
from course.vision import color_center, pixel_to_plane


def test_color_regions_and_ambiguity():
    image = np.zeros((480, 640, 3), np.uint8)
    image[200:220, 300:320] = [255, 255, 0]
    image[100:130, 100:130] = [0, 0, 255]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    assert np.allclose(color_center(hsv, 'yellow'), [309.5, 209.5])
    assert np.allclose(color_center(hsv, 'blue'), [114.5, 114.5])
    image[300:320, 300:320] = [255, 255, 0]
    assert color_center(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), 'yellow') is None


def test_height_planes_are_distinct():
    calibration = dict(position=np.array([.46, 0, 1.2]), rotation=np.eye(3), fovy=42, width=640, height=480)
    cube_top = pixel_to_plane([450, 200], .03, calibration)
    marker_top = pixel_to_plane([450, 200], .0004, calibration)
    assert np.linalg.norm(cube_top-marker_top) > .005
