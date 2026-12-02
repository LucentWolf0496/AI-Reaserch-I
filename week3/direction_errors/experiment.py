"""Paired Baseline and 5 cm Copilot trials under synthetic direction errors."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import dist
from pathlib import Path
import random
from statistics import mean, median

import numpy as np

from course import vision
from course.config import LAYOUTS
from course.logging import Run, TrialLog, dump
from course.observation import observe
from course.run import prepare, reacquire
from course.state_machine import Trial


BLOCK_SIZE = 5
DEADBAND_M = .002
RADIUS_M = .05
PHASES = {'manual_pick': 'yellow', 'manual_place': 'blue'}
CONDITIONS = ('baseline', 'copilot')


class DirectionErrors:
    """Reverse one command per block of five nonzero samples in each phase."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.count = 0
        self.error_slot = None

    def apply(self, command):
        if not np.any(command):
            return command, None, False
        slot = self.count % BLOCK_SIZE
        if slot == 0:
            self.error_slot = self.rng.randrange(BLOCK_SIZE)
        index = self.count
        self.count += 1
        reversed_direction = slot == self.error_slot
        return -command if reversed_direction else command, index, reversed_direction


def design(seed):
    rng = random.Random(seed)
    schedule = []
    for layout_id in range(len(LAYOUTS)):
        for repeat in range(2):
            error_seeds = {phase: rng.getrandbits(64) for phase in PHASES}
            order = list(CONDITIONS)
            rng.shuffle(order)
            for condition in order:
                index = len(schedule)
                schedule.append(dict(trial_id=f't{index:03d}', order=index, seed=seed,
                                     pair=f'L{layout_id}-R{repeat}', layout_id=layout_id, repeat=repeat,
                                     condition=condition, radius=RADIUS_M if condition == 'copilot' else None,
                                     error_seeds=error_seeds))
    return schedule


def observe_again(trial):
    """Use course retry waypoints and include observation in the trial clock."""
    controller = trial.c
    started = trial.elapsed
    observation_goal, return_goal = reacquire(trial)
    controller.move(observation_goal)
    trial.detection = observe(trial.s, controller)
    trial.log.event('retry_detection', sim=trial.elapsed, valid=trial.detection.valid,
                    reason=trial.detection.reason, timestamp=trial.detection.timestamp,
                    targets={key: xy.tolist() for key, xy in trial.detection.targets.items()})
    controller.move(return_goal)
    trial.auto_time += trial.elapsed - started
    trial.need_observation = False
    trial.hover.reset(controller.position[:2])
    trial.transition('manual_pick')


def run_trial(run, spec):
    log = TrialLog(run, spec)
    scene = trial = None
    try:
        scene, controller, detection = prepare(LAYOUTS[spec['layout_id']], run.config)
        log.event('initial_detection', valid=detection.valid, reason=detection.reason,
                  timestamp=detection.timestamp, source=detection.source,
                  targets={key: xy.tolist() for key, xy in detection.targets.items()})
        if not detection.valid:
            raise RuntimeError(f'clean navigation reference unavailable: {detection.reason}')
        references = {key: xy.copy() for key, xy in detection.targets.items()}
        trial = Trial(scene, controller, detection, spec['condition'], spec['radius'], log)
        errors = {phase: DirectionErrors(seed) for phase, seed in spec['error_seeds'].items()}
        ticks_per_sample = round(run.config.input_dt / run.config.control_dt)
        tick = 0
        command = np.zeros(2)
        last_state = None
        while not trial.terminal:
            if trial.need_observation and trial.elapsed < run.config.timeout:
                observe_again(trial)
                last_state = None
            state = trial.state
            if state != last_state:
                command = np.zeros(2)
            sample = (tick % ticks_per_sample == 0 and state in PHASES
                      and trial.elapsed < run.config.timeout)
            if sample:
                reference = references[PHASES[state]]
                actual = controller.position[:2]
                delta = reference - actual
                magnitude = np.linalg.norm(delta)
                intended = delta / magnitude if magnitude > DEADBAND_M else np.zeros(2)
                command, index, flipped = errors[state].apply(intended)
                log.event('synthetic_input', sim=trial.elapsed, state=state, move_index=index,
                          intended_xy=intended.tolist(), applied_xy=command.tolist(), reversed=flipped,
                          actual_xy=actual.tolist(), reference_xy=reference.tolist())
            trial.tick(command, input_tick=sample)
            last_state = state
            tick += 1
    except Exception as exc:
        log.event('exception', detail=repr(exc))
        if trial and not trial.terminal:
            trial.finish(False, 'infrastructure_exception')
        elif not log.done:
            log.finish(success=False, termination_reason='infrastructure_exception', total_sim_time=0.,
                       manual_time=0., auto_time=0., grasp_attempts=0, assistance_count=0,
                       input_tick_count=0, final_position_error=None)
    finally:
        if scene is not None:
            scene.close()
    return json.loads(log.destination.read_text(encoding='utf-8'))


def read_trial(path, spec):
    name = spec['trial_id']
    result = json.loads((path / f'{name}.json').read_text(encoding='utf-8'))
    events = [json.loads(line) for line in (path / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()]
    by_event = {}
    for event in events:
        by_event.setdefault(event['event'], []).append(event)
    inputs = by_event.get('synthetic_input', [])
    sequences = {}
    for phase, seed in spec['error_seeds'].items():
        expected = DirectionErrors(seed)
        sequence = []
        for item in (event for event in inputs if event['state'] == phase):
            command, index, flipped = expected.apply(np.array(item['intended_xy']))
            assert item['move_index'] == index and item['reversed'] == flipped, name
            assert np.array_equal(item['applied_xy'], command), name
            if index is not None:
                sequence.append(flipped)
        full_blocks = len(sequence) // BLOCK_SIZE
        assert all(sum(sequence[i:i + BLOCK_SIZE]) == 1 for i in range(0, full_blocks * BLOCK_SIZE, BLOCK_SIZE)), name
        sequences[phase] = sequence
    moves = sum(map(len, sequences.values()))
    errors = sum(sum(sequence) for sequence in sequences.values())
    assert moves == result['input_tick_count'], name
    terminal, = by_event['terminal']
    assert terminal['success'] == result['success'] and terminal['termination_reason'] == result['termination_reason'], name
    assert result['success'] == (result['termination_reason'] == 'placed_and_stable'), name
    copilot = by_event.get('copilot_trigger', [])
    baseline = by_event.get('baseline_trigger', [])
    assert len(copilot) == result['assistance_count'], name
    assert not (baseline if spec['condition'] == 'copilot' else copilot), name
    for trigger in copilot:
        assert trigger['radius'] == RADIUS_M and trigger['distance'] <= RADIUS_M + 1e-9, name
        assert abs(trigger['distance'] - dist(trigger['actual_xy'], trigger['point'])) <= 1e-9, name
    triggers = copilot or baseline
    missed = sum(not event['attached'] for event in by_event.get('grasp', []))
    success = result['success']
    final_error = result['final_position_error']
    row = dict(trial_id=name, pair=spec['pair'], layout_id=spec['layout_id'], repeat=spec['repeat'],
               condition=spec['condition'], radius_m=spec['radius'], success=success,
               termination_reason=result['termination_reason'], total_sim_s=result['total_sim_time'],
               manual_sim_s=result['manual_time'], auto_sim_s=result['auto_time'], move_samples=moves,
               reversed_samples=errors, observed_error_rate=errors / moves if moves else None,
               pick_trigger_s=next((e['sim'] for e in triggers if e['state'] == 'manual_pick'), None),
               place_trigger_s=next((e['sim'] for e in triggers if e['state'] == 'manual_place'), None),
               pick_triggers=sum(e['state'] == 'manual_pick' for e in triggers),
               place_triggers=sum(e['state'] == 'manual_place' for e in triggers),
               grasp_attempts=result['grasp_attempts'], missed_grasps=missed,
               reobservations=len(by_event.get('retry_detection', [])),
               stable_placement_error_mm=1000 * final_error if success else None,
               result_file=f'{name}.json', events_file=f'{name}.jsonl')
    detection = by_event.get('initial_detection', [{}])[0]
    return row, sequences, detection.get('targets')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(path, schedule):
    rows = []
    paired = {}
    for spec in schedule:
        row, sequences, targets = read_trial(path, spec)
        rows.append(row)
        paired.setdefault(spec['pair'], {})[spec['condition']] = (row, sequences, targets)
    assert len(rows) == 20 and len(paired) == 10
    differences = []
    for pair, trials in paired.items():
        baseline, baseline_sequences, baseline_targets = trials['baseline']
        copilot, copilot_sequences, copilot_targets = trials['copilot']
        both_valid = baseline['termination_reason'] != 'infrastructure_exception' and copilot['termination_reason'] != 'infrastructure_exception'
        if both_valid:
            assert baseline_targets == copilot_targets, pair
        for phase in PHASES:
            common = min(len(baseline_sequences[phase]), len(copilot_sequences[phase]))
            assert baseline_sequences[phase][:common] == copilot_sequences[phase][:common], (pair, phase)
        both_success = baseline['success'] and copilot['success']
        differences.append(dict(pair=pair, layout_id=baseline['layout_id'], baseline_trial=baseline['trial_id'],
                                copilot_trial=copilot['trial_id'], baseline_success=baseline['success'],
                                copilot_success=copilot['success'],
                                baseline_minus_copilot_total_s=baseline['total_sim_s'] - copilot['total_sim_s'] if both_success else None,
                                baseline_minus_copilot_manual_s=baseline['manual_sim_s'] - copilot['manual_sim_s'] if both_success else None,
                                baseline_minus_copilot_auto_s=baseline['auto_sim_s'] - copilot['auto_sim_s'] if both_success else None))
    write_csv(path / 'trials.csv', rows)
    write_csv(path / 'pairs.csv', differences)
    groups = {}
    for condition in CONDITIONS:
        group = [row for row in rows if row['condition'] == condition]
        assert len(group) == 10
        successful = [row for row in group if row['success']]
        moves = sum(row['move_samples'] for row in group)
        errors = sum(row['reversed_samples'] for row in group)
        groups[condition] = dict(trials=len(group), successful=len(successful),
                                 terminations=dict(Counter(row['termination_reason'] for row in group)),
                                 move_samples=moves, reversed_samples=errors, observed_error_rate=errors / moves if moves else None,
                                 grasp_attempts=sum(row['grasp_attempts'] for row in group),
                                 missed_grasps=sum(row['missed_grasps'] for row in group),
                                 pick_trigger_trials=sum(row['pick_triggers'] > 0 for row in group),
                                 place_trigger_trials=sum(row['place_triggers'] > 0 for row in group),
                                 reobservations=sum(row['reobservations'] for row in group),
                                 successful_metrics={key: dict(mean=mean(values), median=median(values),
                                                              min=min(values), max=max(values)) if values else None
                                                     for key in ('total_sim_s', 'manual_sim_s', 'auto_sim_s', 'pick_trigger_s',
                                                                 'place_trigger_s', 'stable_placement_error_mm')
                                                     if (values := [row[key] for row in successful if row[key] is not None]) or not successful})
    paired_summary = {}
    for metric in ('total', 'manual', 'auto'):
        key = f'baseline_minus_copilot_{metric}_s'
        values = [row[key] for row in differences if row[key] is not None]
        paired_summary[metric] = dict(n=len(values), mean=mean(values), median=median(values), min=min(values),
                                      max=max(values), positive=sum(value > 0 for value in values)) if values else dict(n=0)
    summary = dict(groups=groups, paired_baseline_minus_copilot_s=paired_summary)
    dump(path / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='week3/direction_errors/runs')
    args = parser.parse_args()
    run = Run(args.output, kind='synthetic_test')
    print(run.path.resolve(), flush=True)
    schedule = design(run.config.seed)
    dump(run.path / 'schedule.json', schedule)
    dump(run.path / 'experiment.json', dict(layouts_xy_m=LAYOUTS, reversals_per_block=1, block_size=BLOCK_SIZE,
         nominal_error_rate=1 / BLOCK_SIZE, neutral_commands='untouched and excluded from error indexing',
         noise_rule='one uniformly selected slot per block of 5 nonzero commands, separately per manual phase',
         operator='unit XY feedback toward its unperturbed initial RGB centers, zero within the deadband',
         deadband_m=DEADBAND_M, copilot_radius_m=RADIUS_M, rgb_gain=1.0, input_dt_s=run.config.input_dt,
         vision_sha256=hashlib.sha256(Path(vision.__file__).read_bytes()).hexdigest(),
         experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for spec in schedule:
        result = run_trial(run, spec)
        print(f"{spec['order'] + 1:02d}/{len(schedule)} {spec['pair']} {spec['condition']} "
              f"{result['termination_reason']} ({result['total_sim_time']:.2f} sim s)", flush=True)
    summary = summarize(run.path, schedule)
    print(json.dumps(summary, indent=2), flush=True)
    if any('infrastructure_exception' in group['terminations'] for group in summary['groups'].values()):
        raise SystemExit('Review the trial logs for infrastructure errors.')


if __name__ == '__main__':
    main()
