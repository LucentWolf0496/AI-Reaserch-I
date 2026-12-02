import numpy as np
import pytest

from course.policy import Hover


def test_hover_starts_window_at_inclusive_arm_boundary():
    hover = Hover([.32, -.04])
    for t in [0., .5, 1., 2.]:
        assert hover.update(t, [.3299, -.04]) is None
    assert not hover.armed
    assert hover.update(2.1, [.33, -.04]) is None
    assert hover.armed
    for t in [2.40, 2.67, 3.09]:
        assert hover.update(t, [.33, -.04]) is None
    np.testing.assert_allclose(hover.update(3.10, [.33, -.04]), [.33, -.04])


@pytest.mark.parametrize('spread, triggers', [(.005, True), (.0051, False)])
def test_hover_uses_farthest_sample_from_mean(spread, triggers):
    hover = Hover([.36, 0.])
    assert hover.update(0., [.4 - spread, 0.]) is None
    assert hover.update(.5, [.4, 0.]) is None
    result = hover.update(1., [.4 + spread, 0.])
    if triggers:
        np.testing.assert_allclose(result, [.4, 0.])
    else:
        assert result is None


def test_hover_evicts_old_motion_in_timestamp_window():
    hover = Hover([.36, 0.])
    for t, x in [(0., .38), (.13, .4), (.41, .4), (.77, .4), (1.11, .4)]:
        result = hover.update(t, [x, 0.])
        if t < 1.:
            assert result is None
    np.testing.assert_allclose(result, [.4, 0.])


@pytest.mark.parametrize('bad_time, bad_xy', [
    (.6, [float('nan'), 0.]), (float('inf'), [.4, 0.]),
    (.5, [.4, 0.]), (.4, [.4, 0.]), (.6, [.4]),
])
def test_hover_invalid_sample_breaks_window(bad_time, bad_xy):
    hover = Hover([.36, 0.])
    assert hover.update(0., [.4, 0.]) is None
    assert hover.update(.5, [.4, 0.]) is None
    assert hover.update(bad_time, bad_xy) is None
    assert hover.update(1., [.4, 0.]) is None
    assert hover.update(1.98, [.4, 0.]) is None
    np.testing.assert_allclose(hover.update(2., [.4, 0.]), [.4, 0.])


def test_hover_reset_discards_old_window_and_uses_new_anchor():
    hover = Hover([.36, 0.])
    hover.update(0., [.4, 0.])
    hover.update(.9, [.4, 0.])
    hover.reset([.45, 0.])
    assert hover.update(1., [.45, 0.]) is None
    assert hover.update(2., [.459, 0.]) is None
    assert not hover.armed
    assert hover.update(2.1, [.46, 0.]) is None
    assert hover.update(3.09, [.46, 0.]) is None
    np.testing.assert_allclose(hover.update(3.1, [.46, 0.]), [.46, 0.])
    assert hover.update(4.2, [.46, 0.]) is None
