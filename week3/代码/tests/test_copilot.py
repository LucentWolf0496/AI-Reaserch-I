from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from course import state_machine
from course.config import Config
from course.policy import copilot_target
from course.vision import Detection


@pytest.mark.parametrize('radius', [.03, .05, .07])
@pytest.mark.parametrize('stage, color', [('manual_pick', 'yellow'), ('manual_place', 'blue')])
def test_copilot_inclusive_boundary_and_frozen_target(radius, stage, color):
    targets = {'yellow': np.array([.42, -.1]), 'blue': np.array([.53, .12])}
    original = targets[color].copy()
    # A diagonal approaches the boundary by overall XY distance, not per axis.
    approach = np.array([.6, .8]) * radius
    actual = original + approach
    result = copilot_target(actual, stage, targets, radius)
    np.testing.assert_allclose(result, original)
    assert copilot_target(actual + [.00001, .00001], stage, targets, radius) is None
    targets[color][:] = 0
    np.testing.assert_allclose(result, original)


@pytest.mark.parametrize('radius', [.04, -1., np.nan, np.inf, [.05], '.05', None])
def test_copilot_unsupported_radius(radius):
    assert copilot_target([.4, 0.], 'manual_pick', {'yellow': [.4, 0.]}, radius) is None


@pytest.mark.parametrize('target', [None, [np.nan, 0], [np.inf, 0], [.4], [[.4, 0]], ['.4', '0']])
def test_copilot_rejects_invalid_target(target):
    assert copilot_target([.4, 0.], 'manual_pick', {'yellow': target, 'blue': [.4, 0.]}, .05) is None


@pytest.mark.parametrize('valid, targets, reason', [
    (True, {'blue': [.38, 0.]}, 'missing yellow'),
    (True, {'yellow': [np.nan, 0.], 'blue': [.38, 0.]}, 'non-finite yellow'),
    (False, {'yellow': [.38, 0.]}, 'invalid observation with a stale target'),
])
def test_copilot_unavailable_target_keeps_manual_motion(monkeypatch, valid, targets, reason):
    config = Config()
    scene = SimpleNamespace(config=config, data=SimpleNamespace(time=0.))
    controller = SimpleNamespace(goal=np.array([.38, 0., config.hover_height]),
                                 position=np.array([.38, 0., config.hover_height]))
    controller.set_goal = Mock(side_effect=lambda goal: setattr(controller, 'goal', goal.copy()))
    controller.step = Mock(side_effect=lambda: setattr(controller, 'position', controller.goal.copy()))
    log = Mock()
    monkeypatch.setattr(state_machine, 'GraspBackend', Mock())
    monkeypatch.setattr(state_machine, 'dropped', lambda *_: False)
    trial = state_machine.Trial(scene, controller, Detection(targets, valid, reason, 0.), 'copilot', .05, log)
    trial.tick((1, 0), input_tick=True)
    assert trial.state == 'manual_pick'
    assert trial.attempt is None and trial.assistance_count == 0
    assert controller.position[0] == pytest.approx(.38 + config.speed * config.control_dt)
    controller.step.assert_called_once()
    assert not any(c.args[0] == 'copilot_trigger' for c in log.event.call_args_list)
