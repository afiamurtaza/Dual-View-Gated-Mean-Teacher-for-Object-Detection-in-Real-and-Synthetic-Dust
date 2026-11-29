"""Auditable XWOD curation steps used by notebooks/Step0_XWOD_Preprocessing.ipynb.

Original images, labels, and audit evidence are read-only inputs. Unresolved
cases are quarantined; unreviewed similarity edges constrain splitting only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps, __version__ as pillow_version

NAMES = ['person', 'car', 'truck', 'motorcycle', 'bus', 'bicycle']
WEATHERS = ('sand_dust', 'haze_fog', 'uncertain_mixed')
SPLITS = ('train', 'valid', 'test')
PIPELINE_VERSION = '1.0.0'
AUDIT_FILES = ('manifest.json', 'summary.json', 'findings.json',
               'visual_evidence.json', 'source_groups.json', 'visual_review.csv',
               'all_similarity_candidates_review_status.csv')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pixel_sha(im):
    im = im.convert('RGB')
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def snapshot_digest(records):
    s = '\n'.join(f"{r['image_id']}:{r['sha256']}:{r['label_sha256']}"
                  for r in sorted(records, key=lambda x: x['image_id']))
    return hashlib.sha256(s.encode()).hexdigest()


def verify_reusable_export(output, staged_hashes, staged_log):
    """Reuse unchanged dataset bytes despite a new runtime or preview renderer.

    The saved publication and its original provenance remain immutable. Verify
    its own integrity first, then compare every substantive staged artifact.
    A script edit is allowed only when the data, decisions and other logged
    results are identical; a fingerprint alone cannot establish equivalence.
    """
    output = Path(output)
    existing = json.loads((output/'preprocessing_log.json').read_text(encoding='utf-8'))
    saved_hashes = json.loads((output/'metadata/artifact_sha256.json').read_text(encoding='utf-8'))
    actual_files = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    require(actual_files == set(saved_hashes) | {'metadata/artifact_sha256.json'},
            'Existing export inventory changed; preserve it and choose a new output directory.')
    modified = []
    for rel, digest in saved_hashes.items():
        path = (output/rel).resolve()
        require(path.is_relative_to(output.resolve()), 'Invalid saved artifact path')
        if sha(path) != digest:
            modified.append(rel)
    require(not modified, 'Existing export was modified: ' + ', '.join(modified[:6]) +
            '. Preserve it and choose a new output directory.')
    require(set(saved_hashes) == set(staged_hashes), 'Staged export inventory differs from the saved dataset.')
    informational = {'preprocessing_log.json', 'metadata/corrected_preview.jpg'}
    different = sorted(p for p in saved_hashes if saved_hashes[p] != staged_hashes[p])
    substantive = [p for p in different if p not in informational]
    require(not substantive, 'Dataset content differs: ' + ', '.join(substantive[:6]) +
            '. Choose a new output directory.')

    def semantic_log(log):
        result = json.loads(json.dumps(log))
        for key in ('environment', 'run_fingerprint'):
            result.pop(key, None)
        result.get('input_hashes', {}).pop('pipeline_script', None)
        return result

    require(semantic_log(existing) == semantic_log(staged_log),
            'Configuration, source, review decisions or processing results differ. Choose a new output directory.')
    return existing, different


def parse_labels(text, context, bounded=False):
    result = []
    for n, line in enumerate(text.splitlines(), 1):
        require(bool(line.strip()), f'{context}:{n}: blank annotation line')
        values = line.split()
        require(len(values) == 5, f'{context}:{n}: expected class xc yc w h')
        vals = [float(v) for v in values]
        c, x, y, w, h = vals
        require(all(math.isfinite(v) for v in vals), f'{context}:{n}: non-finite values')
        require(c.is_integer() and 0 <= c < len(NAMES), f'{context}:{n}: invalid class')
        require(w > 0 and h > 0, f'{context}:{n}: degenerate box')
        if bounded:
            require(min(x-w/2, y-h/2) >= -1e-10 and max(x+w/2, y+h/2) <= 1+1e-10,
                    f'{context}:{n}: box outside image')
        result.append([int(c), x, y, w, h])
    return result


def labels_text(rows):
    return ''.join(f'{r[0]} ' + ' '.join(f'{v:.12f}' for v in r[1:]) + '\n' for r in rows)


def clip_box(row, width, height, max_overflow=1.01):
    c, x, y, w, h = row
    xy = [x-w/2, y-h/2, x+w/2, y+h/2]
    overflow = max(0, -xy[0]*width, -xy[1]*height,
                   (xy[2]-1)*width, (xy[3]-1)*height)
    require(overflow <= max_overflow, f'Unreviewed overflow: {overflow:.6f}px')
    clipped = [min(1., max(0., v)) for v in xy]
    a, b, d, e = clipped
    require(d > a and e > b, 'Degenerate box after clipping')
    changed = any(abs(v-u) > 1e-8 for v, u in zip(xy, clipped))
    return [int(c), (a+d)/2, (b+e)/2, d-a, e-b], changed, overflow


class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, i):
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


def build_guard(ids, source_groups, pairs):
    """False-positive candidates may co-locate distinct photos, never deduplicate them."""
    uf = UnionFind(ids)
    for g in source_groups:
        for i in g['members'][1:]:
            uf.union(g['members'][0], i)
    for p in pairs:
        if p['review_status'] in ('same_source_image', 'not_visually_reviewed'):
            uf.union(p['image_a'], p['image_b'])
    roots = sorted({uf.find(i) for i in ids})
    names = {r: f'L{n:04d}' for n, r in enumerate(roots, 1)}
    return {i: names[uf.find(i)] for i in ids}


def assign_splits(rows, labels, ratios=(0.70, 0.15, 0.15), seed=42, trials=400):
    """Balance group sizes, weather and per-class image presence, without model scores."""
    require(len(ratios) == 3 and all(v > 0 for v in ratios) and abs(sum(ratios)-1) < 1e-9,
            'Split ratios must be three positive values summing to one')
    groups = defaultdict(list)
    for row in rows:
        groups[row['leakage_group']].append(row)
    require(len(groups) >= 3, 'Too few independent groups for three partitions')
    keys = sorted(groups)
    # Features: total images, two weather counts, 6 sand and 6 haze class-presence counts.
    features = np.zeros((len(keys), 15))
    for j, key in enumerate(keys):
        for r in groups[key]:
            k = 0 if r['weather'] == 'sand_dust' else 1
            features[j, 0] += 1
            features[j, 1+k] += 1
            for c in {v[0] for v in labels[r['image_id']]}:
                features[j, 3+6*k+c] += 1
    totals = features.sum(axis=0)
    target = np.asarray(ratios)[:, None] * totals[None, :]
    scale = np.maximum(target, 2.)
    weights = np.asarray([3., 4., 3.] + [1.]*12)
    # Class and weather coverage is required in each split when >=3 groups can supply it.
    cover = (features > 0).sum(axis=0) >= 3
    cover[0] = True
    rng = random.Random(seed)
    best = None
    def score(counts):
        return float(np.sum(weights * ((counts-target)/scale)**2))
    for _ in range(trials):
        order = sorted(range(len(keys)), key=lambda j: -(features[j, 0]*(1+rng.random()*.35)))
        counts = np.zeros((3, 15))
        assignments = {}
        for j in order:
            candidates = []
            for s in range(3):
                candidate = counts.copy(); candidate[s] += features[j]
                candidates.append(score(candidate) + rng.random()*1e-8)
            s = min(range(3), key=candidates.__getitem__)
            assignments[keys[j]] = SPLITS[s]; counts[s] += features[j]
        missing = int(np.sum(counts[:, cover] == 0))
        objective = score(counts) + missing*10000
        if best is None or objective < best[0]:
            best = (objective, assignments.copy(), counts.copy())
    require(np.all(best[2][:, cover] > 0),
            'Could not satisfy feasible split coverage; increase split_trials or review grouping')
    return best[1], dict(seed=seed, trials=trials, target_ratios=list(ratios),
                        objective=best[0], feature_counts=best[2].astype(int).tolist(),
                        feature_names=['images', 'sand_dust', 'haze_fog'] +
                        [f'{w}:{c}_images' for w in WEATHERS[:2] for c in NAMES],
                        groups_per_class=(features[:, 3:9] > 0).sum(axis=0).astype(int).tolist())


class XWODPipeline:
    def __init__(self, project, output='Dataset/XWOD/xwod_curated_v1', seed=42,
                 ratios=(.70, .15, .15), split_trials=400,
                 overrides='configs/xwod_review_overrides.json'):
        self.project = Path(project).resolve()
        self.source = self.project/'Dataset/XWOD/xwod_dataset/xwod_dataset/xwod-dust'
        self.audit = self.project/'outputs/xwod_audit'
        self.output = (self.project/output).resolve()
        self.work = self.project/'outputs/xwod_preprocessing_v1/work'
        self.overrides_path = (self.project/overrides).resolve()
        require(self.output.is_relative_to(self.project/'Dataset'), 'Output must be under project/Dataset')
        require(not self.output.is_relative_to(self.source.parent.parent), 'Output overlaps original handoff')
        require(self.output != self.project/'Dataset', 'Choose a dataset subdirectory')
        require(not self.work.is_relative_to(self.source.parent.parent), 'Work folder overlaps source')
        self.config = dict(pipeline=PIPELINE_VERSION, output=str(self.output), seed=seed,
                           ratios=list(ratios), split_trials=split_trials,
                           default_training_weather='sand_dust',
                           unresolved_policy='quarantine_entire_confirmed_source_group',
                           duplicate_policy='one_highest_resolution_representative',
                           leakage_policy='all_confirmed_and_unreviewed_candidate_edges')
        self.completed = set()
        self.changes = []

    def _need(self, *steps):
        require(set(steps) <= self.completed, f'Run prerequisite cells first: {steps}')

    def load_inputs(self):
        for f in AUDIT_FILES:
            require((self.audit/f).is_file(), f'Missing audit input: {self.audit/f}')
        self.records = json.loads((self.audit/'manifest.json').read_text(encoding='utf-8'))
        self.byid = {r['image_id']: r for r in self.records}
        require(len(self.byid) == len(self.records), 'Duplicate image IDs in manifest')
        self.summary = json.loads((self.audit/'summary.json').read_text(encoding='utf-8'))
        self.findings = json.loads((self.audit/'findings.json').read_text(encoding='utf-8'))
        self.evidence = json.loads((self.audit/'visual_evidence.json').read_text(encoding='utf-8'))
        self.original_groups = json.loads((self.audit/'source_groups.json').read_text(encoding='utf-8'))
        self.reviews = {r['image_id']: r for r in read_csv(self.audit/'visual_review.csv')}
        self.pairs = read_csv(self.audit/'all_similarity_candidates_review_status.csv')
        self.snapshot = snapshot_digest(self.records)
        require(self.snapshot == self.evidence['source_snapshot_sha256'], 'Evidence snapshot mismatch')
        require(len(self.records) == self.findings['images'], 'Manifest/findings count mismatch')
        require([self.summary['class_map'][str(i)] for i in range(6)] == NAMES, 'Unexpected class order')
        require(set(self.reviews) == set(self.byid), 'Incomplete visual screening ledger')
        members = [i for g in self.original_groups for i in g['members']]
        require(len(members) == len(set(members)) and set(members) == set(self.byid), 'Invalid source groups')
        self.overrides = json.loads(self.overrides_path.read_text(encoding='utf-8'))
        require(self.overrides['source_snapshot_sha256'] == self.snapshot, 'Review overrides are stale')
        require(set(self.overrides) <= {'source_snapshot_sha256', 'groups', 'pairs'}, 'Unknown override section')
        for gid, decision in self.overrides.get('groups', {}).items():
            require(gid in {g['source_group'] for g in self.original_groups}, f'Unknown group {gid}')
            require(set(decision) <= {'decision', 'representative', 'weather', 'labels_yolo', 'reviewer', 'reason'},
                    f'Unknown override field in {gid}')
            require(decision.get('decision') in ('keep', 'quarantine'), f'Invalid decision for {gid}')
            require(bool(decision.get('reviewer')) and bool(decision.get('reason')), f'Explain/review {gid}')
        self.input_hashes = {f: sha(self.audit/f) for f in AUDIT_FILES}
        self.input_hashes['review_overrides'] = sha(self.overrides_path)
        self.input_hashes['pipeline_script'] = sha(Path(__file__))
        data = json.dumps(dict(config=self.config, input_hashes=self.input_hashes), sort_keys=True)
        self.fingerprint = hashlib.sha256(data.encode()).hexdigest()
        self.completed.add('inputs')
        return dict(images=len(self.records), boxes=self.findings['boxes'], snapshot=self.snapshot,
                    source=str(self.source), output=str(self.output),
                    original_weather=dict(Counter(r['weather'] for r in self.records)))

    def verify_source(self):
        self._need('inputs')
        expected_images, expected_labels = set(), set()
        self.labels = {}
        weather_rows = read_csv(self.source.parent/'xwod_weather_final.csv')
        weather = {r['image_path']: r['weather_label'] for r in weather_rows}
        require(len(weather) == len(weather_rows), 'Repeated weather CSV rows')
        for r in self.records:
            iid = r['image_id']; rel = Path(r['image_path'])
            require(not rel.is_absolute() and '..' not in rel.parts and iid == rel.stem,
                    f'Unsafe manifest path: {iid}')
            require(r['split'] in SPLITS and rel.parts[:2] == (r['split'], 'images'), 'Invalid source split')
            img = self.source/rel; label = self.source/r['split']/'labels'/f'{iid}.txt'
            require(img.resolve().is_relative_to(self.source.resolve()) and
                    label.resolve().is_relative_to(self.source.resolve()), 'Symlink escapes source')
            require(sha(img) == r['sha256'] and sha(label) == r['label_sha256'], f'Source changed: {iid}')
            expected_images.add(img.resolve()); expected_labels.add(label.resolve())
            require(weather.get(rel.as_posix()) == r['weather'], f'Weather metadata changed: {iid}')
            with Image.open(img) as im:
                im.verify()
            with Image.open(img) as im:
                orientation = im.getexif().get(274, 1)
                require(orientation == r['exif_orientation'] and orientation in (0, 1, 2),
                        f'Unreviewed EXIF orientation: {iid}')
                canonical = ImageOps.exif_transpose(im).convert('RGB')
                require(canonical.size == (r['width'], r['height']) and
                        pixel_sha(canonical) == r['pixel_sha256'], f'Pixel geometry mismatch: {iid}')
            rows = parse_labels(label.read_text(encoding='utf-8'), iid)
            require(len(rows) == r['box_count'], f'Annotation count mismatch: {iid}')
            self.labels[iid] = rows
        actual_images = {p.resolve() for p in self.source.rglob('*') if p.is_file() and
                         p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.bmp') and not p.name.startswith('._')}
        actual_labels = {p.resolve() for p in self.source.glob('*/labels/*.txt')}
        require(actual_images == expected_images and actual_labels == expected_labels, 'Unexpected/missing source files')
        require(set(weather) == {r['image_path'] for r in self.records}, 'Weather CSV inventory mismatch')
        require(sum(map(len, self.labels.values())) == self.findings['boxes'], 'Total box count mismatch')
        self.completed.add('source')
        return dict(source_images_verified=len(self.records), labels_verified=len(self.labels),
                    all_image_and_label_hashes_match=True, source_is_unchanged=True)

    def correct_classes(self):
        self._need('source')
        require('classes' not in self.completed, 'Restart kernel before reapplying class corrections')
        self.fixed_ids = Counter()
        seen = set()
        for fix in self.evidence['class_corrections']:
            iid, n = fix['image_id'], fix['line']
            require((iid, n) not in seen, 'Repeated correction'); seen.add((iid, n))
            row = self.labels[iid][n-1]
            require(row[0] == fix['old_class'], f'Stale class correction {iid}:{n}')
            require(0 <= fix['new_class'] < 6, 'Invalid corrected class')
            row[0] = fix['new_class']; self.fixed_ids[iid] += 1
            self.changes.append(dict(image_id=iid, line=n, action='class_correction',
                                     before=fix['old_class'], after=fix['new_class'], reason=fix['reason']))
        require(len(seen) == self.findings['confirmed_wrong_class_boxes'], 'Correction count mismatch')
        # An explicitly reviewed representative may have a complete replacement annotation.
        self.override_weather = {}
        for gid, d in self.overrides.get('groups', {}).items():
            if d['decision'] != 'keep':
                continue
            g = next(g for g in self.original_groups if g['source_group'] == gid)
            iid = d.get('representative', g['canonical_high_resolution'])
            require(iid in g['members'], f'Representative is not in {gid}')
            require(d.get('weather') in WEATHERS[:2], f'Kept {gid} needs an unambiguous weather')
            self.override_weather[gid] = d['weather']
            if 'labels_yolo' in d:
                require(isinstance(d['labels_yolo'], list), 'labels_yolo must be a list of YOLO text lines')
                new = parse_labels('\n'.join(d['labels_yolo']), iid, bounded=True)
                require(bool(new), 'This object-detection subset requires at least one box')
                self.changes.append(dict(image_id=iid, action='reviewed_annotation_replacement',
                                         before=self.labels[iid], after=new, reviewer=d['reviewer'], reason=d['reason']))
                self.labels[iid] = new
        self.completed.add('classes')
        return dict(confirmed_class_fixes=len(seen), affected_images=len(self.fixed_ids), class_order=NAMES)

    def normalize_images(self):
        self._need('classes')
        self.normal = {}
        counts = Counter()
        for r in self.records:
            iid = r['image_id']; original = self.source/r['image_path']
            ext = '.png' if r['exif_orientation'] != 1 else original.suffix.lower()
            target = self.work/'normalized/images'/f'{iid}{ext}'
            target.parent.mkdir(parents=True, exist_ok=True)
            if r['exif_orientation'] == 1:
                shutil.copy2(original, target); counts['byte_identical_jpeg_copies'] += 1
            else:
                with Image.open(original) as im:
                    canonical = ImageOps.exif_transpose(im).convert('RGB')
                    Image.frombytes('RGB', canonical.size, canonical.tobytes()).save(target, compress_level=6)
                counts['lossless_png_metadata_cleanup'] += 1
                counts['physical_horizontal_mirrors'] += int(r['exif_orientation'] == 2)
            self.normal[iid] = target
        self.image_transform_counts = dict(counts)
        self.completed.add('images')
        return self.image_transform_counts

    def normalize_boxes(self):
        self._need('images')
        require('boxes' not in self.completed, 'Restart kernel before repeating box normalization')
        clips = Counter()
        for iid, rows in self.labels.items():
            r = self.byid[iid]; normalized = []
            for n, row in enumerate(rows, 1):
                new, changed, overflow = clip_box(row, r['width'], r['height'])
                if changed:
                    clips[iid] += 1
                    self.changes.append(dict(image_id=iid, line=n, action='clip_box_to_image',
                                             before=row.copy(), after=new, overflow_pixels=overflow))
                normalized.append(new)
            self.labels[iid] = normalized
            path = self.work/'normalized/labels'/f'{iid}.txt'; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(labels_text(normalized), encoding='utf-8')
        self.clip_counts = dict(clips)
        self.completed.add('boxes')
        return dict(boundary_clips=sum(clips.values()), images_with_clips=len(clips))

    def verify_normalization(self):
        self._need('boxes')
        for r in self.records:
            iid = r['image_id']
            with Image.open(self.normal[iid]) as im:
                im.verify()
            with Image.open(self.normal[iid]) as im:
                require(im.getexif().get(274, 1) == 1 and pixel_sha(im) == r['pixel_sha256'],
                        f'Normalized image differs from canonical pixels: {iid}')
            label = self.work/'normalized/labels'/f'{iid}.txt'
            parsed = parse_labels(label.read_text(encoding='utf-8'), iid, bounded=True)
            require(len(parsed) == len(self.labels[iid]), f'Serialized count changed: {iid}')
        self.completed.add('normalized_verified')
        return dict(images_decoded=len(self.records), all_pixels_equal_exif_canonical=True,
                    labels_bounded=True, boxes=sum(map(len, self.labels.values())))

    def curate_groups(self):
        self._need('normalized_verified')
        require('curated' not in self.completed, 'Restart kernel to recompute curation')
        uf = UnionFind(self.byid)
        for g in self.original_groups:
            for i in g['members'][1:]: uf.union(g['members'][0], i)
        # Independently include any exact canonical pixel matches missed by prior grouping.
        pixels = {}
        for r in self.records:
            k = r['pixel_sha256']
            if k in pixels: uf.union(pixels[k], r['image_id'])
            pixels[k] = r['image_id']
        by_pair = {p['pair_id']: p for p in self.pairs}
        for pid, d in self.overrides.get('pairs', {}).items():
            require(pid in by_pair, f'Unknown candidate {pid}')
            p = by_pair[pid]
            require(p['review_status'] == 'not_visually_reviewed', f'{pid} already has an audit verdict')
            require(set(d) == {'verdict', 'reviewer', 'reason'}, f'Invalid pair override: {pid}')
            require(d['verdict'] in ('same_source_image', 'different_images') and d['reviewer'] and d['reason'],
                    f'Invalid pair decision {pid}')
            p['review_status'] = d['verdict']
            if d['verdict'] == 'same_source_image': uf.union(p['image_a'], p['image_b'])
        old_gid = {i: g['source_group'] for g in self.original_groups for i in g['members']}
        buckets = defaultdict(list)
        for iid in self.byid: buckets[uf.find(iid)].append(iid)
        self.groups, self.selected, self.quarantined, self.removed = [], [], [], []
        for members in sorted(buckets.values(), key=min):
            members = sorted(members); gids = sorted({old_gid[i] for i in members})
            gid = min(gids)
            overrides = [self.overrides['groups'][g] for g in gids if g in self.overrides.get('groups', {})]
            require(len(overrides) <= 1, f'Merged {gids}: consolidate group overrides before proceeding')
            decision = overrides[0] if overrides else None
            iid = sorted(members, key=lambda i: (-self.byid[i]['width']*self.byid[i]['height'], i))[0]
            reasons = []
            weathers = {self.byid[i]['weather'] for i in members}
            if 'uncertain_mixed' in weathers: reasons.append('uncertain_weather')
            if len(weathers) > 1: reasons.append('conflicting_weather_within_source_group')
            signatures = {tuple(sorted(Counter(r[0] for r in self.labels[i]).items())) for i in members}
            if len(signatures) > 1: reasons.append('annotation_count_or_class_disagreement')
            for i in members:
                review = self.reviews[i]; status = review['annotation_status']
                if review['weather_proposal'] != 'no_change_proposed_at_screening':
                    reasons.append(f"pending_weather_or_provenance_review:{i}")
                allowed = {'no_obvious_error_at_screening_not_certified', 'screening_suspicion_resolved',
                           'exif_alignment_verified', 'boundary_clip_required'}
                if status == 'wrong_class_confirmed' and self.fixed_ids[i]: allowed.add(status)
                if status not in allowed: reasons.append(f'pending_annotation_review:{i}:{status}')
            weather = self.byid[iid]['weather']
            original_reasons = sorted(set(reasons))
            if decision:
                if decision['decision'] == 'quarantine': reasons.append('explicit_reviewer_quarantine')
                else:
                    iid = decision.get('representative', iid)
                    require(iid in members, 'Reviewed representative is outside its group')
                    weather = decision['weather']; reasons = []
            status = 'quarantine' if reasons else 'keep'
            row = dict(source_group=gid, prior_source_groups=gids, members=members,
                       representative=iid, weather=weather, status=status,
                       reasons=sorted(set(reasons)), original_review_flags=original_reasons,
                       review_override=decision)
            self.groups.append(row)
            if reasons:
                for i in members:
                    self.quarantined.append(dict(image_id=i, source_group=gid, reasons=row['reasons']))
            else:
                self.selected.append(dict(image_id=iid, source_group=gid, weather=weather,
                                          original_split=self.byid[iid]['split']))
                for i in members:
                    if i != iid:
                        self.removed.append(dict(image_id=i, source_group=gid, retained_representative=iid,
                                                 reason='confirmed_same_source_photo_variant'))
        require(bool(self.selected), 'Curation retained no images')
        self.completed.add('curated')
        result = dict(confirmed_source_groups=len(self.groups), retained_representatives=len(self.selected),
                      quarantine_images=len(self.quarantined), redundant_variants_excluded=len(self.removed),
                      retained_weather=dict(Counter(r['weather'] for r in self.selected)))
        require(sum(result[k] for k in ('retained_representatives', 'quarantine_images', 'redundant_variants_excluded'))
                == len(self.records), 'Input accounting mismatch')
        self.curation_counts = result
        return result

    def leakage_guard(self):
        self._need('curated')
        self.guard = build_guard(self.byid, self.groups, self.pairs)
        for row in self.selected: row['leakage_group'] = self.guard[row['image_id']]
        self.member_to_selected = {i: g['representative'] for g in self.groups if g['status'] == 'keep'
                                   for i in g['members']}
        self.completed.add('guard')
        sizes = Counter(r['leakage_group'] for r in self.selected)
        return dict(remaining_unreviewed_pairs=sum(p['review_status'] == 'not_visually_reviewed' for p in self.pairs),
                    independent_split_groups=len(sizes), largest_retained_group=max(sizes.values()),
                    note='Candidate edges constrain splits; only confirmed matches remove images.')

    def split(self):
        self._need('guard')
        assignment, self.split_metrics = assign_splits(self.selected, self.labels,
            ratios=self.config['ratios'], seed=self.config['seed'], trials=self.config['split_trials'])
        for row in self.selected: row['split'] = assignment[row['leakage_group']]
        self.completed.add('split')
        self.counts = []
        for weather in WEATHERS[:2]:
            for sp in SPLITS:
                ids = [r['image_id'] for r in self.selected if r['weather'] == weather and r['split'] == sp]
                classes = Counter(v[0] for i in ids for v in self.labels[i])
                self.counts.append(dict(weather=weather, split=sp, images=len(ids), boxes=sum(classes.values()),
                                        **{n: classes[c] for c, n in enumerate(NAMES)}))
        # A sand-only training set must contain all classes present in retained sand.
        sand_classes = {c for row in self.counts if row['weather'] == 'sand_dust' for c in NAMES if row[c]}
        train = next(r for r in self.counts if r['weather'] == 'sand_dust' and r['split'] == 'train')
        require(all(train[c] for c in sand_classes), 'Primary training split misses a retained class')
        return self.counts

    def build_preview(self):
        self._need('split')
        # Spread samples across weather and split, deterministically, rather than cherry-picking detections.
        chosen = []
        for weather in WEATHERS[:2]:
            for sp in SPLITS:
                rows = sorted([r for r in self.selected if r['weather'] == weather and r['split'] == sp],
                              key=lambda r: r['image_id'])
                chosen.extend(rows[:2])
        tile_w, tile_h = 450, 325
        canvas = Image.new('RGB', (tile_w*3, tile_h*math.ceil(len(chosen)/3)), 'white')
        colors = ['red', 'lime', 'cyan', 'orange', 'magenta', 'yellow']
        for j, row in enumerate(chosen):
            with Image.open(self.normal[row['image_id']]) as im:
                tile = ImageOps.contain(im.convert('RGB'), (tile_w-12, tile_h-45))
            draw = ImageDraw.Draw(tile); w, h = tile.size
            for c, x, y, bw, bh in self.labels[row['image_id']]:
                a, b = (x-bw/2)*w, (y-bh/2)*h
                draw.rectangle((a, b, (x+bw/2)*w, (y+bh/2)*h), outline=colors[c], width=2)
                draw.text((max(0, a), max(0, b-12)), NAMES[c], fill=colors[c], stroke_width=1, stroke_fill='black')
            x0, y0 = (j % 3)*tile_w, (j//3)*tile_h
            canvas.paste(tile, (x0+6, y0+35)); draw = ImageDraw.Draw(canvas)
            draw.text((x0+6, y0+5), row['image_id']+'  '+row['split'], fill='black')
            draw.text((x0+6, y0+18), row['weather'], fill='black')
        path = self.work.parent/'corrected_preview.jpg'; path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path, quality=90)
        self.preview = path
        self.completed.add('preview')
        return path

    def export_staging(self):
        self._need('preview')
        require('staging' not in self.completed, 'Restart kernel before creating another export')
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.temp = TemporaryDirectory(prefix='.xwod-curate-', dir=self.output.parent)
        self.staging = Path(self.temp.name)/'dataset'; self.staging.mkdir()
        self.export_manifest = []
        for row in sorted(self.selected, key=lambda r: r['image_id']):
            iid = row['image_id']; sp = row['split']
            rel_img = Path(sp)/'images'/self.normal[iid].name
            rel_lab = Path(sp)/'labels'/f'{iid}.txt'
            for source, rel in [(self.normal[iid], rel_img),
                                (self.work/'normalized/labels'/f'{iid}.txt', rel_lab)]:
                dest = self.staging/rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
            self.export_manifest.append(dict(**row, image_path=rel_img.as_posix(), label_path=rel_lab.as_posix(),
                width=self.byid[iid]['width'], height=self.byid[iid]['height'], box_count=len(self.labels[iid]),
                pixel_sha256=self.byid[iid]['pixel_sha256'], image_sha256=sha(self.staging/rel_img),
                label_sha256=sha(self.staging/rel_lab), source_image_sha256=self.byid[iid]['sha256'],
                source_label_sha256=self.byid[iid]['label_sha256']))
        # Quarantine stays outside all training/validation/test lists.
        for row in self.quarantined:
            iid = row['image_id']
            for source, rel in [(self.normal[iid], Path('quarantine/images')/self.normal[iid].name),
                                (self.work/'normalized/labels'/f'{iid}.txt', Path('quarantine/labels')/f'{iid}.txt')]:
                dest = self.staging/rel; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
        (self.staging/'splits').mkdir()
        for w in WEATHERS[:2]:
            for sp in SPLITS:
                rows = [r for r in self.export_manifest if r['weather'] == w and r['split'] == sp]
                require(bool(rows), f'Empty {w}/{sp} cannot be used as an evaluation list')
                lines = [(self.output/r['image_path']).as_posix() for r in rows]
                (self.staging/'splits'/f'{w}_{sp}.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        configs = {
            'data.yaml': ('splits/sand_dust_train.txt', 'splits/sand_dust_valid.txt', 'splits/sand_dust_test.txt'),
            'data_haze_robustness.yaml': ('splits/sand_dust_train.txt', 'splits/sand_dust_valid.txt', 'splits/haze_fog_test.txt'),
            'data_mixed_weather.yaml': ('train/images', 'valid/images', 'test/images'),
        }
        for name, (train, valid, test) in configs.items():
            text = f'path: {json.dumps(self.output.as_posix())}\ntrain: {train}\nval: {valid}\ntest: {test}\nnc: 6\nnames:\n'
            text += ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES))
            (self.staging/name).write_text(text, encoding='utf-8')
        metadata = self.staging/'metadata'
        dump(metadata/'manifest.json', self.export_manifest)
        dump(metadata/'groups.json', self.groups)
        dump(metadata/'quarantine.json', self.quarantined)
        dump(metadata/'duplicate_exclusions.json', self.removed)
        dump(metadata/'changes.json', self.changes)
        dump(metadata/'split_counts.json', self.counts)
        dump(metadata/'split_optimization.json', self.split_metrics)
        dump(metadata/'candidate_pair_status.json', self.pairs)
        dump(metadata/'class_mapping.json', dict(names=NAMES, xwod_to_coco_category_id={0: 1, 1: 3, 2: 8, 3: 4, 4: 6, 5: 2}))
        dump(metadata/'review_overrides.json', self.overrides)
        for f in AUDIT_FILES:
            dest = metadata/'audit_inputs'/f; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(self.audit/f, dest)
        shutil.copy2(self.preview, metadata/'corrected_preview.jpg')
        self.completed.add('staging')
        return dict(staged_images=len(self.export_manifest), quarantine_images=len(self.quarantined),
                    primary_yaml=str(self.output/'data.yaml'), output_not_published_yet=True)

    def verify_export(self):
        self._need('staging')
        data = self.export_manifest
        require(len({r['image_id'] for r in data}) == len(data), 'Repeated output ID')
        require(len({r['source_group'] for r in data}) == len(data), 'More than one representative per confirmed group')
        require(len({r['pixel_sha256'] for r in data}) == len(data), 'Exact canonical duplicate remains')
        buckets = defaultdict(set)
        for r in data: buckets[r['leakage_group']].add(r['split'])
        require(all(len(v) == 1 for v in buckets.values()), 'Leakage group crosses split boundary')
        selected_by_id = {r['image_id']: r for r in data}
        checked_pairs = 0
        for p in self.pairs:
            a = self.member_to_selected.get(p['image_a']); b = self.member_to_selected.get(p['image_b'])
            if a and b and p['review_status'] in ('same_source_image', 'not_visually_reviewed'):
                require(selected_by_id[a]['split'] == selected_by_id[b]['split'], f'Candidate leakage {p["pair_id"]}')
                checked_pairs += 1
        for r in data:
            img = self.staging/r['image_path']; lab = self.staging/r['label_path']
            with Image.open(img) as im: im.verify()
            with Image.open(img) as im:
                require(im.size == (r['width'], r['height']) and pixel_sha(im) == r['pixel_sha256'],
                        f'Output geometry/pixel mismatch: {r["image_id"]}')
                require(im.getexif().get(274, 1) == 1, 'Unnormalized EXIF')
            rows = parse_labels(lab.read_text(encoding='utf-8'), str(lab), bounded=True)
            require(len(rows) == r['box_count'] and sha(lab) == r['label_sha256'] and sha(img) == r['image_sha256'],
                    'Output annotations or image bytes changed')
        # Test lists against exact expected IDs and disjointness, translating final paths to staging.
        primary_lists = {}
        for w in WEATHERS[:2]:
            for sp in SPLITS:
                path = self.staging/'splits'/f'{w}_{sp}.txt'
                lines = path.read_text(encoding='utf-8').splitlines()
                expected = {r['image_id'] for r in data if r['weather'] == w and r['split'] == sp}
                require({Path(line).stem for line in lines} == expected and len(lines) == len(expected), 'List mismatch')
                for line in lines:
                    absolute = Path(line)
                    require(absolute.is_relative_to(self.output) and (self.staging/absolute.relative_to(self.output)).is_file(),
                            f'Invalid exported image list path: {line}')
                primary_lists[w, sp] = expected
        ids_keep = set(selected_by_id)
        ids_q = {r['image_id'] for r in self.quarantined}
        ids_removed = {r['image_id'] for r in self.removed}
        require(not (ids_keep & ids_q or ids_keep & ids_removed or ids_q & ids_removed), 'Disposition overlap')
        require(ids_keep | ids_q | ids_removed == set(self.byid), 'An input image has no disposition')
        for r in self.records:
            require(sha(self.source/r['image_path']) == r['sha256'] and
                    sha(self.source/r['split']/'labels'/f'{r["image_id"]}.txt') == r['label_sha256'],
                    'Original source changed during preprocessing')
        for f in AUDIT_FILES: require(sha(self.audit/f) == self.input_hashes[f], f'Audit evidence changed: {f}')
        require(sha(self.overrides_path) == self.input_hashes['review_overrides'], 'Overrides changed during this run')
        self.verification = dict(all_checks_passed=True, exported_images=len(data),
            exported_boxes=sum(r['box_count'] for r in data), checked_retained_candidate_pairs=checked_pairs,
            cross_split_confirmed_or_flagged_candidate_pairs=0, exact_canonical_pixel_duplicates=0,
            all_source_hashes_unchanged=True, all_yolo_labels_valid=True,
            known_class_corrections_applied=len(self.evidence['class_corrections']),
            annotation_completeness_certified=False, exhaustive_near_duplicate_review_complete=False)
        dump(self.staging/'metadata/verification.json', self.verification)
        self.completed.add('verified')
        return self.verification

    def publish(self):
        self._need('verified')
        warnings = [
            'All known corrections were applied; retained annotations have not received exhaustive instance-by-instance certification.',
            'Unreviewed similarity pairs are co-located, not asserted to be duplicates. Additional unflagged related images may exist.',
            'Weather labels are visual judgments, not verified physical particle measurements.',
            'Source-video IDs are unavailable: candidate grouping does not prove every underlying video is separated.',
            'Training use and any prior exposure to the original test images must be disclosed; this curated split is not an untouched external test.',
            'No cross-dataset overlap check with COCO/DAWN has been performed.',
        ]
        log = dict(status='READY_FOR_BASELINE_TRAINING_WITH_DISCLOSED_REVIEW_LIMITS',
            ready_for_training=True, exhaustive_annotation_certification=False,
            source=str(self.source), source_snapshot_sha256=self.snapshot,
            run_fingerprint=self.fingerprint, config=self.config, input_hashes=self.input_hashes,
            environment=dict(python=platform.python_version(), Pillow=pillow_version, numpy=np.__version__),
            normalization=self.image_transform_counts, boundary_clips=sum(self.clip_counts.values()),
            curation=self.curation_counts, split_counts=self.counts, verification=self.verification,
            limitations=warnings)
        dump(self.staging/'preprocessing_log.json', log)
        readme = ('XWOD CURATED V1\n\n'
            'Default data.yaml: sand/dust training, validation and test.\n'
            'data_haze_robustness.yaml: same sand training/validation; held-out haze/fog test.\n'
            'data_mixed_weather.yaml: optional mixed sand+haze training and evaluation.\n'
            'The mixed experiment changes weather exposure; report it separately.\n\n'
            'Known class errors and small box overflows are corrected. EXIF is normalized without resizing.\n'
            'One representative per confirmed repeated-photo group; unresolved cases are in quarantine.\n'
            'Flagged unreviewed similarity pairs stay in one split, without treating every candidate as a duplicate.\n'
            'Original split membership is replaced; do not compare scores directly with original XWOD tables.\n'
            'Absolute paths in YAML and lists target this export location. Rebuild to a new output if moving it.\n\n'
            'Source class order: 0 person, 1 car, 2 truck, 3 motorcycle, 4 bus, 5 bicycle.\n'
            'No fixed-size resize, dehazing, augmentation or normalization of RGB intensity was applied.\n'
            'Let the chosen detector letterbox/normalize inputs during training.\n\n'
            'LIMITATIONS\n' + '\n'.join('- '+w for w in warnings) + '\n')
        (self.staging/'README.txt').write_text(readme, encoding='utf-8')
        hashes = {p.relative_to(self.staging).as_posix(): sha(p)
                  for p in sorted(self.staging.rglob('*')) if p.is_file()}
        dump(self.staging/'metadata/artifact_sha256.json', hashes)
        if self.output.exists():
            published_log, informational_differences = verify_reusable_export(self.output, hashes, log)
            self.temp.cleanup(); reused = True
        else:
            self.staging.rename(self.output); self.temp.cleanup(); reused = False
            published_log, informational_differences = log, []
        execution = dict(output=str(self.output), reused_existing_identical_export=reused,
                         current_run_fingerprint=self.fingerprint,
                         published_run_fingerprint=published_log['run_fingerprint'],
                         current_environment=log['environment'],
                         published_environment=published_log['environment'],
                         current_input_hashes=self.input_hashes,
                         informational_differences=informational_differences,
                         dataset_content_verified_identical=True)
        # Record this execution outside the immutable dataset publication.
        dump(self.work.parent/'last_execution.json', execution)
        self.completed.add('published')
        return dict(output=str(self.output), verified=True, reused_existing_identical_export=reused,
                    retained_images=len(self.selected), quarantine_images=len(self.quarantined),
                    yaml=str(self.output/'data.yaml'), summary=published_log, execution=execution)

    def final_check(self):
        self._need('published')
        hashes = json.loads((self.output/'metadata/artifact_sha256.json').read_text(encoding='utf-8'))
        for rel, digest in hashes.items():
            require(sha(self.output/rel) == digest, f'Published artifact changed: {rel}')
        # Final paths now exist, not just translated staging paths.
        for p in (self.output/'splits').glob('*.txt'):
            for line in p.read_text(encoding='utf-8').splitlines():
                require(Path(line).is_file(), f'Missing final image path: {line}')
        return dict(ready_for_training=True, published_files_verified=len(hashes),
                    sand_yaml=str(self.output/'data.yaml'), haze_robustness_yaml=str(self.output/'data_haze_robustness.yaml'),
                    mixed_yaml=str(self.output/'data_mixed_weather.yaml'),
                    verification=str(self.output/'metadata/verification.json'))
