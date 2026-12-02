"""Paired 2x2 RGB gain experiment with the course Copilot and physics."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from unittest.mock import patch

import numpy as np

from course import observation, vision
from course.config import Config, LAYOUTS
from course.logging import Run, TrialLog, dump
from course.run import OBSERVATION, prepare
from course.state_machine import Trial
from week2.vision_extension import week2_reference as original


ROOT = Path(__file__).resolve().parents[2]
RADIUS = .05
GAIN = {'clean': 1., 'dim': .22}
DETECTORS = {'original': original, 'optimized': vision}
CELLS = [(version, lighting) for version in DETECTORS for lighting in GAIN]
# XY offsets (mm) for yellow and blue, applied to each of two course layouts.
OFFSETS = [((0, 0), (0, 0)), ((4, -3), (-5, 2)), ((-3, 5), (3, -4)),
           ((5, 4), (-2, -5)), ((-5, -4), (4, 5))]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def design(config):
    rng = random.Random(config.seed)
    instances, schedule = {}, []
    for layout_id in (0, 2):
        for variation, offsets in enumerate(OFFSETS):
            name = f'L{layout_id}-V{variation}'
            layout = np.round(np.array(LAYOUTS[layout_id]) + np.array(offsets) / 1000, 6)
            instances[name] = dict(layout_id=layout_id, variation=variation,
                                   offsets_mm=offsets, layout_xy_m=layout.tolist())
            cells = CELLS.copy()
            rng.shuffle(cells)
            for version, lighting in cells:
                order = len(schedule)
                schedule.append(dict(trial_id=f't{order:03d}', order=order, seed=config.seed,
                                     instance=name, layout_id=layout_id, repeat=variation,
                                     cv_version=version, lighting=lighting, rgb_gain=GAIN[lighting],
                                     condition='copilot', radius=RADIUS))
    return instances, schedule


def navigation_reference(layout, config):
    # A separate clean run generates public RGB waypoints for the virtual operator.
    with patch.object(observation, 'detect', original.detect):
        scene, _, detection = prepare(layout, config)
    try:
        if not detection.valid:
            raise RuntimeError(f'clean navigation reference failed: {detection.reason}')
        return {key: xy.tolist() for key, xy in detection.targets.items()}
    finally:
        scene.close()


def run_trial(run, spec, instance):
    log = TrialLog(run, spec)
    detector = DETECTORS[spec['cv_version']].detect
    gain = spec['rgb_gain']
    stage = 'initial'
    frame = 0
    navigates_to = {key: np.array(xy) for key, xy in instance['navigation_reference_xy_m'].items()}

    def detect(rgb, calibration, timestamp):
        nonlocal frame
        processed = rgb if gain == 1. else np.rint(rgb * gain).astype(np.uint8)
        result = detector(processed, calibration, timestamp)
        log.event('vision_frame', acquisition=stage, frame=frame, scene_time=float(timestamp),
                  raw_rgb_sha256=sha256(rgb.tobytes()), cv_rgb_sha256=sha256(processed.tobytes()),
                  valid=bool(result.valid), reason=result.reason,
                  targets={key: xy.tolist() for key, xy in result.targets.items()})
        frame += 1
        return result

    def log_observation(result):
        log.event('vision_observation', acquisition=stage, frames_examined=frame,
                  valid=bool(result.valid), reason=result.reason, source=result.source,
                  targets={key: xy.tolist() for key, xy in result.targets.items()})

    scene = trial = None
    try:
        with patch.object(observation, 'detect', detect):
            scene, controller, result = prepare(instance['layout_xy_m'], run.config)
            log_observation(result)
            trial = Trial(scene, controller, result, 'copilot', RADIUS, log)
            ticks_per_input = round(run.config.input_dt / run.config.control_dt)
            tick = retry = 0
            command = np.zeros(2)
            while not trial.terminal:
                if trial.need_observation:
                    retry += 1
                    stage, frame = f'retry_{retry}', 0
                    # Match the course synthetic runner's safe reacquisition path.
                    controller.move(OBSERVATION)
                    trial.detection = observation.observe(scene, controller)
                    log_observation(trial.detection)
                    controller.move([*controller.position[:2], run.config.hover_height])
                    trial.need_observation = False
                    trial.hover.reset(controller.position[:2])
                    command = np.zeros(2)
                sample = tick % ticks_per_input == 0
                if sample and trial.state in ('manual_pick', 'manual_place'):
                    key = 'yellow' if trial.state == 'manual_pick' else 'blue'
                    actual = controller.position[:2]
                    delta = navigates_to[key] - actual
                    distance = np.linalg.norm(delta)
                    command = delta / distance if distance > .002 else np.zeros(2)
                    log.event('synthetic_input', sim=trial.elapsed, state=trial.state,
                              reference_xy=navigates_to[key].tolist(), actual_xy=actual.tolist(),
                              command=command.tolist())
                trial.tick(command, input_tick=sample)
                tick += 1
    except Exception as exc:
        log.event('exception', detail=repr(exc))
        if trial and not trial.terminal:
            trial.finish(False, 'infrastructure_exception')
        elif not log.done:
            log.finish(success=False, termination_reason='infrastructure_exception', total_sim_time=0.,
                       grasp_attempts=0, assistance_count=0, input_tick_count=0, final_position_error=None)
    finally:
        if scene is not None:
            scene.close()
    return json.loads(log.destination.read_text(encoding='utf-8'))


def summarize(run, schedule, instances):
    rows = []
    inputs = {}
    for spec in schedule:
        name = spec['trial_id']
        record = json.loads((run.path / f'{name}.json').read_text(encoding='utf-8'))
        events = [json.loads(line) for line in (run.path / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
        initial = [e for e in events if e['event'] == 'vision_observation' and e['acquisition'] == 'initial']
        frames = [e for e in events if e['event'] == 'vision_frame' and e['acquisition'] == 'initial']
        triggers = [e for e in events if e['event'] == 'copilot_trigger']
        terminal = [e for e in events if e['event'] == 'terminal']
        assert len(terminal) == 1 and terminal[0]['success'] == record['success'], name
        assert terminal[0]['termination_reason'] == record['termination_reason'], name
        assert len(triggers) == record['assistance_count'], name
        assert record['success'] == (record['termination_reason'] == 'placed_and_stable'), name
        assert all(t['state'] in ('manual_pick', 'manual_place') and t['radius'] == RADIUS
                   and t['distance'] <= RADIUS + 1e-9 for t in triggers), name
        targets = {}
        for event in events:
            if event['event'] == 'vision_observation':
                targets = event['targets'] if event['valid'] else {}
            if event['event'] == 'copilot_trigger':
                key = 'yellow' if event['state'] == 'manual_pick' else 'blue'
                assert event['point'] == targets.get(key), name
        if record['termination_reason'] != 'infrastructure_exception':
            assert len(initial) == 1 and initial[0]['frames_examined'] == len(frames), name
            assert not initial[0]['valid'] or len(frames) == 3, name
        initial = initial[0] if initial else {'valid': None, 'reason': 'observation not reached'}
        pick = [t for t in triggers if t['state'] == 'manual_pick']
        place = [t for t in triggers if t['state'] == 'manual_place']
        stable_error = record['final_position_error'] if record['success'] else None
        targets = initial.get('targets', {})
        errors = {color: 1000 * float(np.linalg.norm(np.array(targets[color]) - point))
                  for color, point in zip(('yellow', 'blue'), instances[spec['instance']]['layout_xy_m'])
                  if color in targets}
        inputs[(spec['instance'], spec['cv_version'], spec['lighting'])] = frames
        rows.append(dict(**spec, initial_vision_valid=initial['valid'], initial_vision_reason=initial['reason'],
                         initial_frames=len(frames), yellow_xy_error_mm=errors.get('yellow'), blue_xy_error_mm=errors.get('blue'),
                         pick_takeovers=len(pick), place_takeovers=len(place),
                         first_pick_distance_mm=1000 * pick[0]['distance'] if pick else None,
                         first_place_distance_mm=1000 * place[0]['distance'] if place else None,
                         grasp_attempts=record['grasp_attempts'], success=record['success'],
                         termination_reason=record['termination_reason'], sim_seconds=record['total_sim_time'],
                         stable_placement_error_mm=1000 * stable_error if stable_error is not None else None,
                         result_file=f'{name}.json', events_file=f'{name}.jsonl'))
    paired_slots = 0
    for instance in instances:
        assert sum(row['instance'] == instance for row in rows) == 4, instance
        for index in range(3):
            frames = [inputs[instance, version, light][index] for version, light in CELLS
                      if len(inputs[instance, version, light]) > index]
            if len(frames) >= 2:
                assert len({frame['raw_rgb_sha256'] for frame in frames}) == 1, (instance, index)
                paired_slots += 1
            for lighting in GAIN:
                pair = [inputs[instance, version, lighting][index] for version in DETECTORS
                        if len(inputs[instance, version, lighting]) > index]
                if len(pair) == 2:
                    assert pair[0]['cv_rgb_sha256'] == pair[1]['cv_rgb_sha256'], (instance, lighting, index)
    with (run.path / 'trials.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for version, lighting in CELLS:
        group = [r for r in rows if (r['cv_version'], r['lighting']) == (version, lighting)]
        assert len(group) == 10
        groups[f'{version}_{lighting}'] = dict(
            trials=len(group), vision_valid=sum(r['initial_vision_valid'] is True for r in group),
            pick_takeover_trials=sum(r['pick_takeovers'] > 0 for r in group),
            place_takeover_trials=sum(r['place_takeovers'] > 0 for r in group),
            stable_placements=sum(r['success'] for r in group),
            terminations=dict(Counter(r['termination_reason'] for r in group)),
            vision_reasons=dict(Counter(r['initial_vision_reason'] for r in group if not r['initial_vision_valid'])),
            **{f'mean_{metric}': mean(values) if (values := [r[metric] for r in group if r[metric] is not None]) else None
               for metric in ('yellow_xy_error_mm', 'blue_xy_error_mm', 'stable_placement_error_mm', 'sim_seconds')})
    dump(run.path / 'summary.json', dict(trials=len(rows), paired_instances=len(instances),
         matched_raw_frame_slots=paired_slots, groups=groups))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='week3/visual_disturbance/runs')
    args = parser.parse_args()
    archive = json.loads((ROOT / 'week2/evidence.json').read_text(encoding='utf-8'))
    reference_hash = sha256(Path(original.__file__).read_bytes())
    if reference_hash != archive['source_hashes']['course/vision.py']:
        raise RuntimeError('original CV differs from the week 2 archive')
    run = Run(args.output, kind='synthetic_test')
    print(run.path.resolve(), flush=True)
    instances, schedule = design(run.config)
    dump(run.path / 'schedule.json', schedule)
    for instance in instances.values():
        instance['navigation_reference_xy_m'] = navigation_reference(instance['layout_xy_m'], run.config)
    dump(run.path / 'experiment.json', dict(
        experiment='week3_visual_disturbance_2x2', instances=instances, gains=GAIN, radius_m=RADIUS,
        rgb_transform='clip-free uint8 round(RGB * gain) on all CV frames',
        navigation='shared per-instance reference from separate unperturbed original CV observation; '
                   'actual-position feedback at course input rate with 2 mm deadband',
        timeout_sim_s=run.config.timeout, reference_sha256=reference_hash,
        optimized_sha256=sha256(Path(vision.__file__).read_bytes()), script_sha256=sha256(Path(__file__).read_bytes())))
    for spec in schedule:
        result = run_trial(run, spec, instances[spec['instance']])
        print(f"{spec['order'] + 1:02d}/40 {spec['instance']} {spec['cv_version']} {spec['lighting']} "
              f"{result['termination_reason']} ({result['assistance_count']} takeovers, "
              f"{result['total_sim_time']:.2f} sim s)", flush=True)
    groups = summarize(run, schedule, instances)
    print(json.dumps(groups, indent=2), flush=True)
    if any('infrastructure_exception' in group['terminations'] for group in groups.values()):
        raise SystemExit('Infrastructure errors are present. Review the affected logs.')


if __name__ == '__main__':
    main()
