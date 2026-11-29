"""Meaningful guardrail and isolated end-to-end tests; never modify the real source."""
import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

from xwod_preprocessing import (NAMES, XWODPipeline, build_guard, clip_box,
                                 dump, parse_labels, pixel_sha, sha, snapshot_digest,
                                 verify_reusable_export)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


class PreprocessingTests(unittest.TestCase):
    def test_reuse_across_environment_and_preview_changes_preserves_saved_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            log = dict(config={'seed': 42}, source_snapshot_sha256='same_source',
                       input_hashes={'pipeline_script': 'old_script', 'review_overrides': 'same_reviews'},
                       environment={'python': '3.13', 'Pillow': '11'}, run_fingerprint='old_run',
                       verification={'all_checks_passed': True})
            dump(root/'preprocessing_log.json', log)
            for rel, data in [('train/images/a.png', b'unchanged image bytes'),
                              ('train/labels/a.txt', b'0 .5 .5 .2 .2\n'),
                              ('splits/sand_dust_train.txt', b'a.png\n'),
                              ('metadata/corrected_preview.jpg', b'old preview')]:
                p = root/rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
            saved = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*') if p.is_file()}
            dump(root/'metadata/artifact_sha256.json', saved)
            current = json.loads(json.dumps(log))
            current['environment'] = {'python': '3.10', 'Pillow': '12'}
            current['run_fingerprint'] = 'new_run'
            current['input_hashes']['pipeline_script'] = 'fixed_publication_script'
            staged = dict(saved, **{'preprocessing_log.json': 'different_runtime_metadata',
                                   'metadata/corrected_preview.jpg': 'different_renderer'})
            published, differences = verify_reusable_export(root, staged, current)
            self.assertEqual(published['environment'], log['environment'])
            self.assertEqual(set(differences), {'preprocessing_log.json', 'metadata/corrected_preview.jpg'})
            self.assertTrue(all(sha(root/p) == digest for p, digest in saved.items()))
            # Different actual results are still incompatible, even with matching file inventories.
            current['config']['seed'] = 99
            with self.assertRaises(ValueError): verify_reusable_export(root, staged, current)
            current['config']['seed'] = 42
            for rel in ('train/images/a.png', 'train/labels/a.txt', 'splits/sand_dust_train.txt'):
                changed = dict(staged); changed[rel] = 'new_data'
                with self.assertRaises(ValueError): verify_reusable_export(root, changed, current)
            (root/'train/labels/a.txt').write_text('tampered')
            with self.assertRaises(ValueError): verify_reusable_export(root, staged, current)

    def test_rejects_invalid_boxes_without_silently_deleting_them(self):
        for text in ['6 .5 .5 .2 .2', '0 nan .5 .2 .2', '0 .5 .5 0 .2', '0.5 .5 .5 .2 .2']:
            with self.assertRaises(ValueError): parse_labels(text, 'test')
        with self.assertRaises(ValueError): clip_box([0, .99, .5, .2, .2], 100, 100)
        row, changed, overflow = clip_box([0, .99, .5, .04, .2], 100, 100)
        self.assertTrue(changed); self.assertAlmostEqual(overflow, 1)
        self.assertAlmostEqual(row[1]+row[3]/2, 1)

    def test_guard_keeps_transitive_paths_through_excluded_images(self):
        groups = [dict(members=[i]) for i in ['a', 'q', 'b', 'c']]
        pairs = [dict(image_a='a', image_b='q', review_status='not_visually_reviewed'),
                 dict(image_a='q', image_b='b', review_status='not_visually_reviewed'),
                 dict(image_a='b', image_b='c', review_status='different_images')]
        guard = build_guard(['a', 'q', 'b', 'c'], groups, pairs)
        self.assertEqual(guard['a'], guard['b'])
        self.assertNotEqual(guard['b'], guard['c'])

    def make_fixture(self, root):
        source = root/'Dataset/XWOD/xwod_dataset/xwod_dataset/xwod-dust'
        audit = root/'outputs/xwod_audit'
        records, reviews, weather = [], [], []
        for n in range(20):
            iid = f'fixture_{n:03d}'; sp = ['train', 'valid', 'test'][n % 3]
            rel = Path(sp)/'images'/f'{iid}.jpg'; path = source/rel; path.parent.mkdir(parents=True, exist_ok=True)
            if n == 17:
                shutil.copy2(source/records[16]['image_path'], path)
            else:
                im = Image.new('RGB', (40, 30))
                im.putdata([((x*5+n*7) % 256, (y*7+n*11) % 256, (x+y+n*13) % 256)
                            for y in range(30) for x in range(40)])
                exif = Image.Exif()
                if n == 0: exif[274] = 2
                if n == 1: exif[274] = 0
                im.save(path, quality=94, exif=exif)
            rows = ['0 .20 .5 .1 .2'] + [f'{c} .5 .5 .2 .2' for c in range(1, 6)]
            if n == 0: rows[1] = '1 .99 .5 .04 .2'
            lab = source/sp/'labels'/f'{iid}.txt'; lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text('\n'.join(rows)+'\n')
            w = 'sand_dust' if n < 10 else 'haze_fog' if n < 19 else 'uncertain_mixed'
            with Image.open(path) as im:
                orientation = im.getexif().get(274, 1)
                pixels = pixel_sha(ImageOps.exif_transpose(im))
            records.append(dict(image_id=iid, image_path=rel.as_posix(), split=sp, weather=w,
                                sha256=sha(path), label_sha256=sha(lab), width=40, height=30,
                                exif_orientation=orientation, pixel_sha256=pixels, box_count=6))
            reviews.append(dict(image_id=iid, weather_proposal='second_opinion' if n == 18 else 'no_change_proposed_at_screening',
                                annotation_status='wrong_class_confirmed' if n == 0 else 'no_obvious_error_at_screening_not_certified'))
            weather.append(dict(image_path=rel.as_posix(), weather_label=w))
        groups = []
        for n, r in enumerate(records):
            if n == 17: continue
            members = [r['image_id']] if n != 16 else ['fixture_016', 'fixture_017']
            groups.append(dict(source_group=f'S{n:04d}', members=members, canonical_high_resolution=members[0]))
        dump(audit/'manifest.json', records)
        dump(audit/'summary.json', dict(class_map={str(i): c for i, c in enumerate(NAMES)}))
        dump(audit/'findings.json', dict(images=20, boxes=120, confirmed_wrong_class_boxes=1))
        dump(audit/'source_groups.json', groups)
        digest = snapshot_digest(records)
        dump(audit/'visual_evidence.json', dict(source_snapshot_sha256=digest,
            class_corrections=[dict(image_id='fixture_000', line=1, old_class=0, new_class=2, reason='Fixture correction')]))
        write_rows(audit/'visual_review.csv', reviews)
        write_rows(source.parent/'xwod_weather_final.csv', weather)
        write_rows(audit/'all_similarity_candidates_review_status.csv', [dict(pair_id='M0001',
            image_a='fixture_000', image_b='fixture_001', review_status='not_visually_reviewed')])
        dump(root/'configs/xwod_review_overrides.json', dict(source_snapshot_sha256=digest, groups={}, pairs={}))
        return records

    def run_pipeline(self, root):
        p = XWODPipeline(root, split_trials=40)
        p.load_inputs(); p.verify_source(); p.correct_classes(); p.normalize_images()
        p.normalize_boxes(); p.verify_normalization(); p.curate_groups(); p.leakage_guard()
        p.split(); p.build_preview(); p.export_staging(); p.verify_export()
        return p

    def test_full_pipeline_publication_rerun_and_tamper_protection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); records = self.make_fixture(root)
            p = self.run_pipeline(root)
            self.assertEqual(len(p.selected), 17)
            self.assertEqual(len(p.quarantined), 2)
            self.assertEqual(len(p.removed), 1)
            self.assertEqual(sum(p.clip_counts.values()), 1)
            # Display-space boxes stay at x=.20 even though EXIF-2 pixels are mirrored.
            self.assertAlmostEqual(p.labels['fixture_000'][0][1], .2)
            self.assertEqual(p.labels['fixture_000'][0][0], 2)
            self.assertEqual(p.guard['fixture_000'], p.guard['fixture_001'])
            result = p.publish(); p.final_check()
            self.assertFalse(result['reused_existing_identical_export'])
            for r in records:
                self.assertEqual(sha(p.source/r['image_path']), r['sha256'])
            rerun = self.run_pipeline(root)
            self.assertEqual(p.counts, rerun.counts)
            self.assertTrue(rerun.publish()['reused_existing_identical_export'])
            rerun.final_check()
            # Output tampering must be detected, not overwritten with a fresh copy.
            target = p.output/p.export_manifest[0]['label_path']
            target.write_text(target.read_text()+'0 .5 .5 .1 .1\n')
            with self.assertRaises(ValueError): p.final_check()
            third = self.run_pipeline(root)
            with self.assertRaises(ValueError): third.publish()
            third.temp.cleanup()

    def test_source_change_fails_before_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); self.make_fixture(root)
            p = XWODPipeline(root); p.load_inputs()
            r = p.records[0]
            label = p.source/r['split']/'labels'/f'{r["image_id"]}.txt'
            label.write_text('0 .5 .5 .1 .1\n')
            with self.assertRaises(ValueError): p.verify_source()
            self.assertFalse(p.output.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
