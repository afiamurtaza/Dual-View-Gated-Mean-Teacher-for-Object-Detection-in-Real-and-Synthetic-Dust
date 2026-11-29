"""Step 0: grouped 2-fold split of the 265 XWOD sand/dust images by leakage_group.

Images from one leakage group (near-duplicates / same source) always stay in one fold, so tuning
on fold A and testing on fold B never sees the same scene twice. Greedy balancing of
relative box and image imbalance. Deterministic.
"""
from collections import Counter, defaultdict
from rd_common import FOLDS, MANIFEST, gt, read, save, stream_order


def main():
    g = gt()
    by_xwod = {im['xwod_image_id']: im['id'] for im in g['images']}
    manifest = [m for m in read(MANIFEST) if m['weather'] == 'sand_dust']
    assert len(manifest) == len(by_xwod) == 265
    groups = defaultdict(list)
    for m in manifest:
        groups[m['leakage_group']].append(by_xwod[m['image_id']])
    boxes = Counter(a['image_id'] for a in g['annotations'])
    # AP is scored per object, so balance boxes first, then images (both relative to the total).
    nb = {k: sum(boxes[i] for i in groups[k]) for k in groups}
    order = sorted(groups, key=lambda k: (-nb[k], -len(groups[k]), k))
    folds = {'A': [], 'B': []}
    tb, ti = sum(nb.values()), 265

    def cost(f, k):
        b = {x: sum(boxes[i] for i in folds[x]) + (nb[k] if x == f else 0) for x in folds}
        n = {x: len(folds[x]) + (len(groups[k]) if x == f else 0) for x in folds}
        return (abs(b['A'] - b['B'])/tb + abs(n['A'] - n['B'])/ti, f)
    for k in order:
        folds[min(folds, key=lambda f: cost(f, k))].extend(groups[k])
    # Deterministic refinement: swap one group from A with one from B while that lowers the imbalance.
    side = {k: ('A' if groups[k][0] in set(folds['A']) else 'B') for k in groups}

    def total(side):
        b = {f: sum(nb[k] for k in groups if side[k] == f) for f in 'AB'}
        n = {f: sum(len(groups[k]) for k in groups if side[k] == f) for f in 'AB'}
        return abs(b['A'] - b['B'])/tb + abs(n['A'] - n['B'])/ti
    best = total(side); improved = True
    while improved:
        improved = False
        for a in sorted(k for k in groups if side[k] == 'A'):
            for b in sorted(k for k in groups if side[k] == 'B'):
                side[a], side[b] = 'B', 'A'
                c = total(side)
                if c < best - 1e-12:
                    best, improved = c, True; break
                side[a], side[b] = 'A', 'B'
            if improved:
                break
    folds = {f: [i for k in sorted(groups) if side[k] == f for i in groups[k]] for f in 'AB'}
    stream = stream_order()
    pos = {i: n for n, i in enumerate(stream)}
    cls = {c['id']: c['name'] for c in g['categories']}
    summary = {}
    for f, ids in folds.items():
        ids.sort(key=pos.get)          # keep the frozen stream order inside each fold
        s = set(ids)
        summary[f] = dict(images=len(ids), boxes=sum(boxes[i] for i in ids),
                          leakage_groups=len({k for k in groups if groups[k][0] in s}),
                          boxes_per_class=dict(Counter(cls[a['category_id']] for a in g['annotations'] if a['image_id'] in s)),
                          largest_group=max(len(groups[k]) for k in groups if groups[k][0] in s))
    assert not set(folds['A']) & set(folds['B']) and len(folds['A']) + len(folds['B']) == 265
    save(FOLDS, dict(rule='grouped by leakage_group; greedy balance of relative box + image imbalance, then pairwise group swaps; stream order kept',
                     source_gt=str(g.get('info', {}).get('description', 'xwod_sand_dust.json')),
                     folds=folds, summary=summary))
    for f, s in summary.items():
        print(f, s)


if __name__ == '__main__':
    main()
