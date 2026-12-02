"""Compare the archived week-two detector with production detect on paired RGB frames."""
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import week2_reference as old
from course import vision as new
from course.config import LAYOUTS
from course.controller import Controller
from course.logging import code_version
from course.run import OBSERVATION
from course.scene import Scene

# Additional layouts reserved for evaluation. Only the evaluator uses world truth.
ADDITIONAL = [((.40, .085), (.525, -.17)), ((.535, -.075), (.395, .125)),
              ((.455, -.025), (.57, .085))]
DETECTORS = {'week2': old.detect, 'optimized': new.detect}


def capture(layout):
    scene = Scene(layout)
    try:
        c = Controller(scene)
        c.move(OBSERVATION)
        # Match the capture time of the default three-frame course observation.
        steps = round(scene.config.camera_dt / scene.config.control_dt)
        for _ in range(3 * steps):
            c.step()
        truth = dict(yellow=scene.truth_cube()[:2].copy(), blue=np.array(layout[1]))
        return scene.rgb(), scene.calibration(), truth
    finally:
        scene.close()


def cases(rgb, seed):
    yield 'clean', True, rgb
    for gain in (.45, .22):
        yield f'global_gain_{gain}', True, np.rint(rgb * gain).astype(np.uint8)
    rng = np.random.default_rng(seed)
    noisy = rgb.copy()
    ys, xs = rng.integers(0, rgb.shape[0], 250), rng.integers(0, rgb.shape[1], 250)
    noisy[ys, xs] = np.where(np.arange(250)[:, None] % 2, [255, 255, 0], [0, 0, 255])
    yield '250_color_speckles', True, noisy
    # Hand-crafted image interventions for evaluating rejection, not detector inputs.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    x, y, w, h = cv2.boundingRect(cv2.inRange(hsv, *old.HSV_RANGES['yellow']))
    # Cover the entire visual cube including antialiased edges.
    missing = rgb.copy()
    missing[y-2:y+h+2, x-2:x+w+2] = 235
    yield 'yellow_missing', False, missing
    extra = rgb.copy()
    extra[100:116, 240:256] = [250, 250, 0]
    yield 'duplicate', False, extra
    fake = missing.copy()
    fake[100:110, 240:250] = [250, 250, 0]
    yield 'undersized_impostor', False, fake
    # Losing a quarter of the silhouette should inhibit guidance even if residual hue is clean.
    covered = rgb.copy()
    covered[y-2:y+round(h*.25), x-2:x+w+2] = 235
    yield 'strip_occlusion_25pct', False, covered
    shadow = rgb.copy()
    patch = shadow[y-2:y+h+2, x-2:x+w+2]
    patch[:] = np.rint(patch * .22).astype(np.uint8)
    yield 'local_shadow', True, shadow
    # RGB cannot distinguish a geometrically and photometrically identical substitute.
    fake = missing.copy()
    fake[100:116, 240:256] = [250, 250, 0]
    yield 'equal_size_impostor', False, fake


def benchmark(frames, calibration, repeats=20):
    # Balanced paired ordering. Time only the public detect call, including conversion
    # and projection. Rendering, loading, scoring, and the call to the other version are outside it.
    samples = {name: [] for name in DETECTORS}
    for detect in DETECTORS.values():
        for rgb in frames:
            detect(rgb, calibration, 0.)
    for i in range(repeats):
        for j, rgb in enumerate(frames):
            order = list(DETECTORS) if (i+j) % 2 == 0 else list(reversed(DETECTORS))
            for name in order:
                start = perf_counter_ns()
                DETECTORS[name](rgb, calibration, 0.)
                samples[name].append((perf_counter_ns()-start)/1e6)
    return {k: dict(n=len(v), median_ms=float(np.median(v)), p95_ms=float(np.percentile(v,95)))
            for k, v in samples.items()}


def aim_figure(rgb):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    x,y,w,h = cv2.boundingRect(cv2.inRange(hsv, *old.HSV_RANGES['yellow']))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout='constrained')
    for ax, module, caption in zip(axes, (old,new), ('Whole yellow region', 'Top-face estimate')):
        u,v = module.color_center(hsv,'yellow')
        ax.imshow(rgb[y-3:y+h+3,x-3:x+w+3], interpolation='nearest')
        ax.plot(u-x+3,v-y+3,'+',color='#b00040',markersize=17,markeredgewidth=2)
        ax.set_title(f'{caption}\n({u:.1f}, {v:.1f}) px')
        ax.set_axis_off()
    fig.savefig(HERE/'aim_comparison.png', dpi=160)
    plt.close(fig)


def main():
    reference_hash = hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest()
    archive = json.loads((ROOT/'week2/evidence.json').read_text(encoding='utf-8'))
    assert reference_hash == archive['source_hashes']['course/vision.py']
    rows = []
    timings = defaultdict(list)
    captured = [capture(layout) for layout in [*LAYOUTS,*ADDITIONAL]]
    aim_figure(captured[0][0])
    for i, (rgb, camera, truth) in enumerate(captured):
        for case, should_accept, img in cases(rgb, 1000+i):
            if case in ('clean', '250_color_speckles'):
                timings[case].append(img)
            for version, detector in DETECTORS.items():
                d = detector(img, camera, 0.)
                mm = {k: float(1000*np.linalg.norm(d.targets[k]-truth[k]))
                      for k in truth} if d.valid else {}
                ok = (d.valid and max(mm.values()) < 4) if should_accept else not d.valid
                rows.append(dict(layout=i, split='course' if i < len(LAYOUTS) else 'additional',
                                 case=case, expected_valid=should_accept, detector=version,
                                 valid=d.valid, correct=ok, yellow_mm=mm.get('yellow'), blue_mm=mm.get('blue')))
    with (HERE/'paired_cases.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for case in dict.fromkeys(r['case'] for r in rows):
        summary[case] = {}
        for version in DETECTORS:
            subset = [r for r in rows if r['case']==case and r['detector']==version]
            summary[case][version] = {'correct':sum(r['correct'] for r in subset),'total':len(subset),
                                       'accepted':sum(r['valid'] for r in subset)}
    # Paired single-change ablations; only this evaluator temporarily substitutes a rule.
    ablations = {}
    for label, case, change in [
        ('whole_region_center', 'clean', patch.object(new, '_yellow_top_center', lambda v, c, center: center)),
        ('fixed_value_80', 'global_gain_0.22', patch.object(new, '_value_floor', lambda hsv: 80)),
        ('omit_size_prior', 'undersized_impostor', patch.object(new, '_center',
            lambda hsv, color, floor, expected_area, original=new._center: original(hsv, color, floor))),
    ]:
        with change:
            correct = 0
            yellow_errors = []
            for i, (rgb, camera, truth) in enumerate(captured):
                _, expected, img = next(item for item in cases(rgb, 1000+i) if item[0] == case)
                result = new.detect(img, camera, 0.)
                if result.valid:
                    distances = {k: float(1000*np.linalg.norm(result.targets[k]-truth[k])) for k in truth}
                    yellow_errors.append(distances['yellow'])
                    correct += int(expected and max(distances.values()) < 4)
                else:
                    correct += int(not expected)
        ablations[label] = dict(case=case, total=len(captured), correct=correct,
                                mean_accepted_yellow_mm=float(np.mean(yellow_errors)) if yellow_errors else None)
    speed = {case:benchmark(frames, captured[0][1]) for case,frames in timings.items()}
    meta = dict(course_hash=code_version(), reference_sha256=reference_hash, opencv=cv2.__version__,
                python=platform.python_version(), cpu=platform.processor(), threads=cv2.getNumThreads(),
                quality=summary, latency=speed, ablations=ablations)
    (HERE/'comparison.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2))

if __name__ == '__main__':
    main()
