"""Step 1 (GPU part): oracle ceiling on real XWOD sand/dust.

Same detector, adapters, engine (AdamW 1e-3, K=4, EMA 0.99), stream order and generic student view as
the R11 Generic MT arm, but the teacher's pseudo-labels are replaced by the TRUE boxes of each batch.
This is a diagnostic upper bound, not a method: it says how much this engine could gain on real dust if
the teacher were perfect. Read-out = online student AP50 on the raw input, predict-before-update
(identical to R11). Also scores the terminal student on all 265 images afterwards (no learning).

The main project's code is imported read-only. The only in-memory change is that rtt_v2's pseudo-label
selector is swapped for one that returns the queued oracle labels; no file outside outputs/dvg_mt changes.
Usage:  python s1_oracle.py --seeds 2026 2027
"""
import argparse
import time

import numpy as np
import torch

from rd_common import OUT, main_import, save

main_import()
import final_experiment as F          # noqa: E402  (read-only: runner, streams, evaluator)
import rtt_v2                         # noqa: E402
from yoo_reference import make_input  # noqa: E402

EXP = 'xwod_sand_dust'
_queue = []
_original_select = rtt_v2.select_pseudo_labels


def _oracle_select(pred, *args, **kwargs):
    return _queue.pop(0) if _queue else _original_select(pred, *args, **kwargs)


def oracle_labels(runner, gt_by_image, image_id):
    g = [a for a in gt_by_image[image_id] if not a.get('iscrowd', 0)]
    boxes = np.array([[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2], a['bbox'][1]+a['bbox'][3]]
                      for a in g], np.float32).reshape(-1, 4)
    classes = np.array([runner.native[a['category_id']] for a in g], np.int64)
    return dict(boxes=boxes, classes=classes, scores=np.ones(len(g), np.float32))


def run(seed, out_dir):
    r = F.FinalRunner()
    settings = dict(r.base_settings, seed=seed)
    torch.manual_seed(seed); np.random.seed(seed)
    m = rtt_v2.RTTv2(F.ROOT, settings, r.engine, r.l1, r.l0, 'raw', 'generic')
    batches = list(r.batches(EXP))                   # sets r.ids
    gt_by_image = r.gt_by_image_exp(EXP)
    online, started = [], time.perf_counter()
    rtt_v2.select_pseudo_labels = _oracle_select
    try:
        for ids, images in batches:
            _queue[:] = [oracle_labels(r, gt_by_image, i) for i in ids]
            out, targets, log = m.adapt_batch(images, record_restored=False)
            assert not _queue
            for i, inst in zip(ids, out['student_input']):
                online.extend(r.to_dets(i, inst))
    finally:
        rtt_v2.select_pseudo_labels = _original_select
    seconds = time.perf_counter() - started
    m.student.eval(); terminal = []
    with torch.no_grad():
        for ids, images in batches:
            for i, im in zip(ids, images):
                terminal.extend(r.to_dets(i, m.student([make_input(im, m.cfg)[0]])[0]['instances'].to('cpu')))
    gt = r.gt_path(EXP)
    res = dict(seed=seed, images=len(r.ids), seconds=seconds, updates=m.updates,
               online_student=r.metrics(gt, online), terminal_student_all_images=r.metrics(gt, terminal),
               note='oracle: true boxes replace pseudo-labels; diagnostic ceiling only')
    save(out_dir/f'seed{seed}/result.json', res)
    save(out_dir/f'seed{seed}/predictions_online.json', online)
    save(out_dir/f'seed{seed}/predictions_terminal.json', terminal)
    print(f'ORACLE s{seed} online AP50={100*res["online_student"]["mAP50"]:.2f} '
          f'terminal AP50={100*res["terminal_student_all_images"]["mAP50"]:.2f} {seconds:.0f}s', flush=True)
    del m; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027])
    a = ap.parse_args()
    for s in a.seeds:
        run(s, OUT/'step1/oracle')


if __name__ == '__main__':
    main()
