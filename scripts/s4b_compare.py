"""Step 4b: paired comparisons of the main model against restore-to-teach (RT-Channel) and the restoration front end.

Reads existing predictions only (no new runs):
  XWOD full 265-image stream (R11 order): main model raw / fused  vs  RT-Channel, Generic MT, Frozen (R11 runs, same seeds)
  COCO eval clean/mild/moderate/severe:   main model fused        vs  RT-Channel and the frozen front end (channel)
Writes outputs/dvg_mt/step4/main_vs_baselines.json.
"""
import numpy as np

from rd_common import FINAL, OUT, SEEDS, gt, main_import, read, save
from s1_offline import fuse

S4 = OUT/'step4'
COCO = ('eval_clean', 'eval_mild', 'eval_moderate', 'eval_severe')


def _p(folder, ro):
    raw = read(folder/'predictions_student_input.json')
    return raw if ro == 'raw' else fuse([raw, read(folder/'predictions_student_restored.json')])


def _r11(arm, stream, seed):
    return read(FINAL/arm/stream/(f'seed{seed}' if seed else '')/'predictions_student_input.json')


def main(B=500):
    main_import()
    import fast_bootstrap as fb
    import final_experiment as F
    rng = np.random.default_rng(2026); rep = {'xwod_full_stream': {}, 'synthetic': {}}
    ci = lambda x: f'{x["point"]:+.2f} [{x["ci95"][0]:+.2f},{x["ci95"][1]:+.2f}]'
    g = gt()
    print('XWOD full stream (265 images): main model minus baseline')
    for ro in ('raw', 'tta'):
        rows = []
        for s in SEEDS:
            a = _p(S4/'runs/sel/full'/f'seed{s}', ro)
            rows.append(dict(seed=s, vs_rtt_channel=fb.paired(g, a, _r11('rtt_channel', 'xwod_sand_dust', s), B, rng),
                             vs_generic=fb.paired(g, a, _r11('generic_ts', 'xwod_sand_dust', s), B, rng),
                             vs_frozen=fb.paired(g, a, _r11('frozen_raw', 'xwod_sand_dust', None), B, rng)))
            print(f'  {ro} s{s}: vs RT-Channel {ci(rows[-1]["vs_rtt_channel"])}  vs Generic {ci(rows[-1]["vs_generic"])}'
                  f'  vs Frozen {ci(rows[-1]["vs_frozen"])}')
        rep['xwod_full_stream'][ro] = rows
    print('COCO eval: main model (fused) minus baseline')
    for e in COCO:
        ge = read(F.EVAL_GT/f'{e}.json'); rows = []
        for s in SEEDS:
            a = _p(S4/'runs/sel'/e/f'seed{s}', 'tta')
            rows.append(dict(seed=s, vs_rtt_channel=fb.paired(ge, a, _r11('rtt_channel', e, s), B, rng),
                             vs_frontend_channel=fb.paired(ge, a, _r11('frozen_frontend_channel', e, None), B, rng)))
            print(f'  {e} s{s}: vs RT-Channel {ci(rows[-1]["vs_rtt_channel"])}  vs front end {ci(rows[-1]["vs_frontend_channel"])}')
        rep['synthetic'][e] = rows
    save(S4/'main_vs_baselines.json', rep)


if __name__ == '__main__':
    main()
