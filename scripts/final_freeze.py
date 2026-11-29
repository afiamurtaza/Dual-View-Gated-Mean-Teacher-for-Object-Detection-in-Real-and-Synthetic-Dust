"""Freeze the final arms, data, streams and metrics BEFORE any held-out score (run before the Step 4 notebook's experiments).

No model is run here. The script:
  1. builds evaluator-only ground truth (XWOD 0-based class ids, same as the dev evaluator) for the frozen
     COCO eval/probe splits and the curated XWOD sand/dust and haze/fog pools;
  2. writes the declared XWOD online stream order (seed 2026 shuffle, batch 4; image paths only);
  3. checks that the carried arms share checkpoint, adapters, engine and configured update budget (from the Step 3 records);
  4. lists label counts / dataset caveats; and
  5. writes configs/final_freeze_v1.json plus a hash record, refusing to overwrite an existing freeze.

Usage: python final_freeze.py
"""
from pathlib import Path
from collections import Counter
import csv
import glob
import json
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from coco_project import ProjectPaths, relabel_coco_to_xwod, save, sha, frozen_inventory, XWOD_NAMES  # noqa: E402

FREEZE = ROOT/'configs/final_freeze_v1.json'
OUT = ROOT/'outputs/final_v1'
EVAL_GT = OUT/'evaluator_only'
STREAMS = OUT/'xwod_streams'


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def coco_gt(paths):
    """Relabel the frozen COCO eval/probe annotations to the XWOD 0-based ids used by the shared evaluator."""
    out = {}
    src = {'eval_clean': paths.processed/'splits/eval.json', 'probe_clean': paths.processed/'splits/probe.json'}
    src.update({f'eval_{s}': paths.processed/f'synth/eval/{s}.json' for s in ('mild', 'moderate', 'severe')})
    for name, p in src.items():
        data = relabel_coco_to_xwod(read(p))
        save(EVAL_GT/f'{name}.json', data)
        out[name] = dict(source=str(p.relative_to(ROOT)), source_sha256=sha(p), images=len(data['images']),
                         boxes=len(data['annotations']),
                         per_class=dict(Counter(XWOD_NAMES[a['category_id']] for a in data['annotations'])))
    return out


def stream_ids(paths, stem):
    with (paths.processed/'streams'/f'{stem}.meta.csv').open(newline='', encoding='utf-8') as f:
        return [int(r['image_id']) for r in csv.DictReader(f)]


def xwod_gt_and_streams(paths):
    """COCO-format XWOD ground truth (scoring only) and the declared online order. Pixels are read in place."""
    rows = sorted(read(paths.xwod/'metadata/manifest.json'), key=lambda r: r['image_id'])
    info = {}
    for weather in ('sand_dust', 'haze_fog'):
        sel = [r for r in rows if r['weather'] == weather]
        images, anns, ann_id = [], [], 1
        for k, r in enumerate(sel, 1):
            assert sha(paths.xwod/r['image_path']) == r['image_sha256'], r['image_id']
            images.append(dict(id=k, file_name=r['image_path'], width=r['width'], height=r['height'],
                               xwod_image_id=r['image_id'], source_group=r['source_group'], curated_split=r['split']))
            lines = (paths.xwod/r['label_path']).read_text(encoding='utf-8').splitlines()
            assert len(lines) == r['box_count']
            for line in lines:
                c, xc, yc, w, h = map(float, line.split())
                x, y = max(0., (xc-w/2)*r['width']), max(0., (yc-h/2)*r['height'])
                bw, bh = min(w*r['width'], r['width']-x), min(h*r['height'], r['height']-y)
                anns.append(dict(id=ann_id, image_id=k, category_id=int(c), bbox=[x, y, bw, bh], area=bw*bh, iscrowd=0))
                ann_id += 1
        data = dict(info={'description': f'Curated XWOD {weather}; XWOD 0-based ids; evaluator only'}, licenses=[],
                    images=images, annotations=anns, categories=[{'id': i, 'name': n} for i, n in enumerate(XWOD_NAMES)])
        save(EVAL_GT/f'xwod_{weather}.json', data)
        order = [im['id'] for im in images]
        random.Random(2026).shuffle(order)
        by_id = {im['id']: im for im in images}
        STREAMS.mkdir(parents=True, exist_ok=True)
        (STREAMS/f'xwod_{weather}.txt').write_text(''.join(by_id[i]['file_name']+'\n' for i in order), encoding='utf-8')
        with (STREAMS/f'xwod_{weather}.meta.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(['step', 'image_id', 'path'])
            w.writerows([n, i, by_id[i]['file_name']] for n, i in enumerate(order))
        per_class = Counter(XWOD_NAMES[a['category_id']] for a in anns)
        info[weather] = dict(images=len(images), boxes=len(anns), per_class=dict(per_class),
                             images_without_boxes=sum(1 for im in images if not any(a['image_id'] == im['id'] for a in anns)),
                             sizes=dict(Counter(f"{im['width']}x{im['height']}" for im in images).most_common(5)),
                             source_groups=len({im['source_group'] for im in images}),
                             stream=f'outputs/final_v1/xwod_streams/xwod_{weather}.txt')
    return info


def budget_check(protocol):
    """Same checkpoint/adapters/engine for every carried arm; realised optimiser steps from R6 records."""
    steps = {}
    for f in glob.glob(str(ROOT/'outputs/rtt_v2/*/*/seed*/result.json')):
        r = read(f); steps.setdefault(r['condition'], {}).setdefault(r['method'], set()).add(r['optimizer_steps'])
    return dict(source_checkpoint=protocol['source_checkpoint'], adapters=protocol['adapters'],
                engine=protocol['common_engine'],
                configured_budget='K inner steps per batch for every arm; a batch with no pseudo-label above threshold takes no step',
                realised_optimizer_steps_dev={c: {m: sorted(v) for m, v in d.items()} for c, d in steps.items()})


def main():
    assert not FREEZE.exists(), f'{FREEZE} exists: the freeze is immutable. Create a new version instead.'
    paths = ProjectPaths(ROOT)
    protocol = read(ROOT/'configs/rtt_v2_protocol.json')
    before = frozen_inventory(paths)
    coco = coco_gt(paths)
    assert len(stream_ids(paths, 'streamA_moderate')) == 92 and len(stream_ids(paths, 'probe_retention')) == 47
    eval_ids = {im['id'] for im in read(EVAL_GT/'eval_moderate.json')['images']}
    assert set(stream_ids(paths, 'streamA_moderate')) == eval_ids
    xwod = xwod_gt_and_streams(paths)
    r6 = ROOT/'outputs/rtt_v2/summary.json'
    freeze = {
        'version': 'final-freeze-v1',
        'declared': '2026-11-28, after the R6 dev report and before any model has seen COCO eval, probe, or XWOD images',
        'basis': dict(rtt_v2_protocol_sha256=sha(ROOT/'configs/rtt_v2_protocol.json'), r6_summary_sha256=sha(r6),
                      code_sha256={n: sha(HERE/n) for n in ('rtt_v2.py', 'rtt_v2_experiment.py', 'fast_bootstrap.py',
                                                            'teacher_student.py', 'yoo_reference.py')}),
        'selection_rule': (
            'Decided on dev (R6) only, by the declared R2 rule. (a) The final method is rtt_channel, the declared primary arm, '
            'whose comparisons with generic_ts and frozen_raw were SUPPORTED on all three seeds. (b) Carry every arm needed to '
            're-test those supported claims and the teacher-side controls of the same question (rtt_shared for Q2, rtt_enhance for Q1), '
            'because the supported effect is on the teacher side. (c) Do not carry student-side Q3 arms: neither declared Q3 '
            'comparison was supported (dtl0-rtt_channel +1.12/+0.28; dtl0-tint -0.36/-0.33). (d) The arm with the best dev point '
            'estimate (rtt_channel_tint) is NOT chosen by eye. (e) No setting is changed from R6.'),
        'final_method': dict(name='rtt_channel', teacher_view='channel-dependent Level-1 restoration', student_view='generic augmentation',
                             deployment_readouts=['student on raw input (primary)', 'student on channel-restored input (secondary)']),
        'arms': dict(adaptive={'generic_ts': ['raw', 'generic'], 'rtt_enhance': ['enhance', 'generic'],
                               'rtt_shared': ['shared', 'generic'], 'rtt_channel': ['channel', 'generic']},
                     frozen={'frozen_raw': 'raw', 'frozen_frontend_channel': 'channel', 'frozen_frontend_shared': 'shared',
                             'frozen_frontend_enhance': 'enhance'}),
        'not_carried': {'rtt_channel_dtl0': 'Q3 not supported on dev', 'rtt_channel_tint': 'Q3 not supported on dev',
                        'R7 gate': 'declared R5 go/no-go failed', 'R8 recovery/order on dev': 'not run (time; lowest priority in the risk table)',
                        'R9 base-paper rerun': 'not run; v1 record reported with the engine caveat', 'DAWN': 'not audited; optional'},
        'settings': dict(seeds=protocol['seeds'], batch_size=4, common_engine=protocol['common_engine'],
                         restoration=protocol['restoration'], student_views=protocol['student_views'],
                         source_checkpoint=protocol['source_checkpoint'], adapters=protocol['adapters']),
        'experiments': [
            dict(tier=1, name='xwod_sand_dust', data='265 curated XWOD sand/dust representatives (all curated splits; labels for scoring only)',
                 stream='outputs/final_v1/xwod_streams/xwod_sand_dust.txt', gt='outputs/final_v1/evaluator_only/xwod_sand_dust.json',
                 arms='all adaptive x 3 seeds + all frozen', retention=True),
            dict(tier=1, name='coco_eval_moderate_severe', data='92 frozen COCO eval scenes, synthetic moderate and severe dust',
                 stream='Dataset/.../processed/coco6/streams/streamA_{moderate,severe}.txt', gt='outputs/final_v1/evaluator_only/eval_{condition}.json',
                 arms='all adaptive x 3 seeds + all frozen', retention=True),
            dict(tier=2, name='coco_eval_mild_clean', data='92 frozen COCO eval scenes, mild and clean (harm checks)',
                 stream='streamA_{mild,clean}.txt', arms='all adaptive x 3 seeds + all frozen', retention=True),
            dict(tier=3, name='xwod_haze_fog', data='121 curated XWOD haze/fog representatives (other-weather control)',
                 stream='outputs/final_v1/xwod_streams/xwod_haze_fog.txt', gt='outputs/final_v1/evaluator_only/xwod_haze_fog.json',
                 arms='generic_ts, rtt_channel x 3 seeds + all frozen', retention=False),
            dict(tier=4, name='clear_dust_clear_moderate', data='frozen cdc_moderate stream: 24 clear probe + 92 dusty eval + 23 different clear probe',
                 arms='generic_ts, rtt_channel x 3 seeds + frozen_raw, frozen_frontend_channel', retention=False,
                 note='probe scenes are part of this stream, so the 47-scene retention readout is not applied to it'),
        ],
        'run_order': 'tier 1 before tier 2 before tier 3 before tier 4; seed-major inside a tier. If time runs out, unfinished tiers are reported as not run.',
        'retention': 'terminal student (no learning) on the 47 frozen probe scenes minus the source detector on the same scenes; 500-resample paired CI; 0.5-point guard reported',
        'primary_metric': 'online predict-before-update student AP50 on the raw input, mean over 3 seeds',
        'secondary_metrics': ['AP50-95', 'per-class AP50 (bicycle not interpreted on XWOD)', 'student on channel-restored input',
                              'teacher AP50', 'pseudo-label count/precision/recall at 0.7', 'retention', 'seconds per image', 'peak GPU memory',
                              'XWOD: estimated r_c distribution and restoration fallback rate vs synthetic dust'],
        'confirmatory_comparisons': [['rtt_channel', 'generic_ts', 'restored teacher (supported on dev)'],
                                     ['rtt_channel', 'frozen_raw', 'overall (supported on dev)']],
        'secondary_comparisons': [['rtt_channel', 'rtt_shared', 'Q2 channel dependence'], ['rtt_channel', 'rtt_enhance', 'Q1 physics vs enhancement'],
                                  ['rtt_shared', 'rtt_enhance', 'shared restoration vs enhancement'], ['generic_ts', 'frozen_raw', 'engine'],
                                  ['rtt_channel@restored', 'frozen_frontend_channel', 'Q5 adaptation on top of the front end'],
                                  ['frozen_frontend_channel', 'frozen_raw', 'front end alone'],
                                  ['frozen_frontend_channel', 'frozen_frontend_enhance', 'front end: physics vs enhancement']],
        'decision_rules': {
            'coco_eval': 'Same as R2: seed-mean > 0 in moderate AND severe, AND for every seed the 95% paired CI excludes 0 in at least one of them.',
            'xwod_sand_dust': 'Single condition: seed-mean > 0 AND for every seed the 95% paired CI excludes 0. Frozen-vs-frozen comparisons use one CI.',
            'secondary': 'Reported with the same rule; not adjusted for multiple comparisons.'},
        'uncertainty': protocol['uncertainty'] + ' XWOD: scene bootstrap over images (near-duplicate groups were already reduced to one representative).',
        'budget_check': budget_check(protocol),
        'data_counts': dict(coco=coco, xwod=xwod),
        'caveats_declared_before_scores': [
            'Synthetic COCO dust uses the same scattering model the restorer inverts (circularity); XWOD is the transfer test.',
            'XWOD labels follow XWOD annotation conventions, not COCO; absolute AP is not comparable between the two datasets.',
            f"XWOD sand/dust bicycle support is tiny ({xwod['sand_dust']['per_class'].get('bicycle', 0)} boxes): per-class bicycle AP is not interpreted.",
            'All 265 sand/dust representatives are used because no model fitting or selection uses XWOD labels; the curated train/valid/test split names are irrelevant here.',
            'XWOD image sizes vary (mostly 640x640 and 1280x720); the detector resizes as in dev.',
            'Haze/fog is outside the dust prior design; it is a control, not a target.',
            'Three seeds on the same images are not independent datasets; GPU nondeterminism is about 0.7 AP50 on 63 scenes.',
            'Realised optimiser steps can differ slightly between arms when a batch has no pseudo-label above 0.7 (seen on dev severe: generic_ts 60 vs 64).',
            'No setting changes after the first final score. A crashed run restarts from source with the same seed.'],
        'untouched_until_now': 'COCO eval (92), probe (47), XWOD and DAWN have not been passed through any model in this project protocol before this freeze.',
    }
    save(FREEZE, freeze)
    after = frozen_inventory(paths)
    assert after == before, 'Frozen dataset files changed during freeze!'
    save(OUT/'freeze_record.json', dict(freeze_sha256=sha(FREEZE),
                                        evaluator_files={p.name: sha(p) for p in sorted(EVAL_GT.glob('*.json'))},
                                        xwod_streams={p.name: sha(p) for p in sorted(STREAMS.glob('*'))},
                                        frozen_dataset_files=sum(map(len, after.values()))))
    print('freeze written:', FREEZE, 'sha256', sha(FREEZE))
    print('COCO:', {k: (v['images'], v['boxes']) for k, v in coco.items()})
    print('XWOD:', json.dumps(xwod, indent=1))
    print('Frozen dataset files unchanged:', sum(map(len, after.values())))


if __name__ == '__main__':
    main()
