"""Build notebooks/Step0_XWOD_Preprocessing.ipynb: for every step, a text cell followed by its code cell.

This script only WRITES the notebook; it does not run it. Running the notebook rebuilds
Dataset/XWOD/xwod_curated_v1/, so it is needed only when you rebuild the data (see Dataset/README.md, step X4).

If the notebook already exists, the saved outputs of each code cell are kept (matched by cell id),
so the record of the original run is not lost. Pass --no-outputs to write an empty notebook instead.
"""
from pathlib import Path
from textwrap import dedent
import ast, sys
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'notebooks/Step0_XWOD_Preprocessing.ipynb'

INTRO = '''
# Step 0 · Preparing the real sand/dust data (XWOD)

**What this notebook does.** It turns the raw XWOD dust download into the cleaned dataset that every experiment
uses as its real-dust test set. It fixes known label errors, removes duplicate photos, sets aside images we
could not check, and makes new train / valid / test lists that keep near-identical photos together.

**Do you need to run it?** Only if you want to rebuild the data yourself. The result notebooks (Steps 1 to 5)
read saved results from `outputs/` and do not need it. To rebuild, first follow `Dataset/README.md` (steps X1 to X3),
then run every cell from top to bottom in a fresh kernel.

**What it reads and writes.**
- Reads the original images in `Dataset/XWOD/xwod_dataset/xwod_dataset/xwod-dust/` (never changed), the audit
  results in `outputs/xwod_audit/`, and the review decisions in `configs/xwod_review_overrides.json`.
- Writes the cleaned dataset to `Dataset/XWOD/xwod_curated_v1/` and its working files to `outputs/xwod_preprocessing_v1/`.

**About the saved outputs below.** They are from the original run, made before the project folders were tidied.
At that time the cleaned dataset was at `Dataset/xwod_curated_v1`; it is now at `Dataset/XWOD/xwod_curated_v1`.
The content is the same.

**How our experiments use the result.** We do not train on XWOD. All 265 sand/dust images
(train + valid + test lists together) form one real-dust test stream. The haze/fog images and the
`.yaml` detector files are made by the pipeline but are not used by our experiments.
'''

# (heading + text, code). The heading number is the step inside this notebook.
STEPS = [
    ('''
    ## 1. Set up the run
    Find the project folder and choose the settings: output folder, random seed 42, target split sizes
    70 / 15 / 15 %, and 400 random split attempts. If you change any input or decision, use a new output folder name.
    ''', r'''
    from pathlib import Path
    import sys, json
    from IPython.display import display, Markdown, Image as DisplayImage

    # Usually automatic. Set this if the notebook is opened from somewhere else.
    PROJECT_HINT = None  # e.g. Path(r"C:\\path\\to\\Project")
    candidates = [Path(PROJECT_HINT).resolve()] if PROJECT_HINT else [Path.cwd(), *Path.cwd().parents]
    PROJECT = next((p for p in candidates if (p / 'scripts/xwod_preprocessing.py').is_file()
                    and (p / 'outputs/xwod_audit/manifest.json').is_file()), None)
    if PROJECT is None:
        raise FileNotFoundError('Set PROJECT_HINT to the project folder that contains scripts/ and outputs/xwod_audit/.')
    sys.path.insert(0, str(PROJECT / 'scripts'))
    from xwod_preprocessing import XWODPipeline, NAMES

    OUTPUT = 'Dataset/XWOD/xwod_curated_v1'  # use a new name after changing inputs or decisions
    SEED = 42
    RATIOS = (0.70, 0.15, 0.15)  # targets; whole groups are assigned, so actual counts differ a little
    SPLIT_TRIALS = 400
    pipeline = XWODPipeline(PROJECT, output=OUTPUT, seed=SEED, ratios=RATIOS, split_trials=SPLIT_TRIALS)
    print('Project:', PROJECT)
    print('Output:', pipeline.output)
    print('Class order:', dict(enumerate(NAMES)))
    '''),
    ('''
    ## 2. Load the audit and review decisions
    Load the audit results, the class map, the visual review decisions, and any extra decisions in
    `configs/xwod_review_overrides.json`. If the source images are not the version that was audited, the run stops.
    ''', r'''
    input_summary = pipeline.load_inputs()
    display(input_summary)
    '''),
    ('''
    ## 3. Check the original files
    Check every original image and label: its SHA-256 hash, that it opens, its EXIF orientation and size,
    and that each label line is valid. Nothing may be missing or extra.
    ''', r'''
    source_verification = pipeline.verify_source()
    display(source_verification)
    '''),
    ('''
    ## 4. Fix wrong class labels
    Apply the 20 confirmed fixes found in the audit (18 people labelled as car, and 2 trucks labelled as person),
    by image and label line. If a label does not have the expected old class, the run stops instead of guessing.
    ''', r'''
    class_corrections = pipeline.correct_classes()
    display(class_corrections)
    '''),
    ('''
    ## 5. Fix image orientation
    Some photos are stored mirrored and rely on an EXIF flag. These are mirrored once and saved as lossless PNG.
    Their boxes were already drawn on the displayed image, so the boxes are not changed. All other JPEGs are
    copied unchanged. Nothing is resized or enhanced.
    ''', r'''
    image_normalization = pipeline.normalize_images()
    display(image_normalization)
    '''),
    ('''
    ## 6. Fix boxes that cross the image edge
    Boxes that go past the image edge by at most 1.01 pixels are clipped to the edge. A larger overflow,
    or a box with no area, stops the run. Small boxes are kept.
    ''', r'''
    box_normalization = pipeline.normalize_boxes()
    display(box_normalization)
    '''),
    ('''
    ## 7. Check the corrected copy
    Reopen every corrected image and label, check that all boxes are inside the image, and check that every
    image still has the same pixels as the original. With no extra review decisions, the expected totals are
    20 class fixes, 77 clipped boxes and 3,321 boxes.
    ''', r'''
    normalization_verification = pipeline.verify_normalization()
    if not pipeline.overrides.get('groups'):
        assert class_corrections['confirmed_class_fixes'] == 20
        assert box_normalization['boundary_clips'] == 77
        assert normalization_verification['boxes'] == 3321
    display(normalization_verification)
    '''),
    ('''
    ## 8. Remove duplicates and set aside unclear images
    XWOD often contains the same photo more than once (crops, mirrored copies). For each confirmed group of
    copies, keep one: the highest-resolution one, with the image id as the tie break. Labels are never merged
    across copies.

    Set aside ("quarantine") groups that we could not resolve: unclear weather or origin, objects that seem to be
    missing a box, or copies whose labels disagree for no known reason. Quarantine can be undone: record a review
    decision and rebuild under a new folder name.
    ''', r'''
    curation = pipeline.curate_groups()
    display(curation)
    '''),
    ('''
    ## 9. Keep near-identical photos together
    Pairs that the audit flagged as possibly similar, but did not confirm, are not deleted. Instead, they are always
    put in the same split, so a photo cannot appear in train while its near-copy is in test. This only covers the
    flagged pairs; other related images could exist.
    ''', r'''
    guard_summary = pipeline.leakage_guard()
    display(guard_summary)
    '''),
    ('''
    ## 10. Make the new train / valid / test splits
    Assign whole groups to splits with the fixed seed, aiming for the target sizes and a similar mix of weather and
    classes in each split. Detector accuracy is never used to choose the split. The table shows the result.
    ''', r'''
    split_counts = pipeline.split()
    columns = ['weather', 'split', 'images', 'boxes'] + NAMES
    header = '| ' + ' | '.join(columns) + ' |\n| ' + ' | '.join(['---']*len(columns)) + ' |\n'
    body = '\n'.join('| ' + ' | '.join(str(r[c]) for c in columns) + ' |' for r in split_counts)
    display(Markdown(header + body))
    print('Targets:', RATIOS, '| Seed:', SEED, '| Candidates evaluated:', SPLIT_TRIALS)
    '''),
    ('''
    ## 11. Look at a sample of the corrected labels
    A fixed sample of images from every split, with their boxes drawn. This is a quick visual check, not a full
    check of every label. If something is wrong, stop here, record the decision and rebuild under a new folder name.
    ''', r'''
    preview_path = pipeline.build_preview()
    display(DisplayImage(filename=str(preview_path)))
    print('Preview:', preview_path)
    '''),
    ('''
    ## 12. Put the dataset together
    Copy the kept images, labels and split lists into a staging folder, together with the list of quarantined
    images and a record of every change. It also writes three detector `.yaml` files (sand/dust only; sand/dust
    with a haze/fog test; mixed weather). Our experiments do not use the `.yaml` files.
    ''', r'''
    staged_export = pipeline.export_staging()
    display(staged_export)
    '''),
    ('''
    ## 13. Final checks
    Check the staged dataset: valid labels, unchanged pixels, one copy per confirmed group, no exact duplicate
    images, no flagged pair split across train / valid / test, correct split lists, every input image accounted
    for, and the original files unchanged. All checks must pass.
    ''', r'''
    export_verification = pipeline.verify_export()
    display(export_verification)
    assert export_verification['all_checks_passed']
    '''),
    ('''
    ## 14. Publish the dataset
    Move the checked dataset to its final folder. If an identical dataset is already there, it is reused and its
    original record is kept. If anything differs (images, labels, splits, settings or decisions), the run stops:
    use a new folder name.
    ''', r'''
    published = pipeline.publish()
    print('Published:', published['output'])
    print('Retained images:', published['retained_images'])
    print('Quarantined images:', published['quarantine_images'])
    print('Reused identical export:', published['reused_existing_identical_export'])
    print('Current execution environment:', published['execution']['current_environment'])
    print('Original publication environment:', published['execution']['published_environment'])
    print('Execution record:', pipeline.work.parent / 'last_execution.json')
    '''),
    ('''
    ## 15. Final status
    Check the published files and list the known limits of the cleaned dataset.

    **Result of the original run:** 386 images kept (265 sand/dust, 121 haze/fog) and 115 set aside.
    The sand/dust split is 185 / 40 / 40 images.
    ''', r'''
    final_status = pipeline.final_check()
    display(final_status)
    print('\nDefault sand/dust configuration:\n')
    print((pipeline.output / 'data.yaml').read_text(encoding='utf-8'))
    print('Documented limitations:')
    for item in published['summary']['limitations']:
        print('-', item)
    '''),
]


def old_outputs():
    """Saved outputs of the existing notebook, by cell id, without the old in-code step headings."""
    if '--no-outputs' in sys.argv or not DEST.exists():
        return {}
    keep = {}
    for c in nbf.read(DEST, as_version=4).cells:
        if c.cell_type != 'code':
            continue
        outs = []
        for o in c.get('outputs', []):
            text = o.get('data', {}).get('text/markdown', '') if o.output_type == 'display_data' else ''
            if text.startswith('## Step ') or text.startswith('Quarantine is a reversible'):
                continue  # these headings are now markdown cells
            outs.append(o)
        keep[c.get('id')] = (outs, c.get('execution_count'))
    return keep


saved = old_outputs()
nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_markdown_cell(dedent(INTRO).strip(), id='xwod-intro'))
for i, (text, code) in enumerate(STEPS, 1):
    nb.cells.append(nbf.v4.new_markdown_cell(dedent(text).strip(), id=f'xwod-text-{i:02d}'))
    cell = nbf.v4.new_code_cell(dedent(code).strip() + '\n', id=f'xwod-step-{i:02d}')
    ast.parse(cell.source, filename=f'XWOD preprocessing step {i}')
    if cell.id in saved:
        cell.outputs, cell.execution_count = saved[cell.id]
    nb.cells.append(cell)
nb.metadata = dict(kernelspec=dict(display_name='adv_cv_project', language='python', name='adv_cv_project'),
                   language_info=dict(name='python'),
                   xwod=dict(description='Rebuilds Dataset/XWOD/xwod_curated_v1; a text cell before each code cell.',
                             steps=len(STEPS)))
nbf.validate(nb)
DEST.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, DEST)
print(f'Wrote {DEST} with {len(STEPS)} steps; kept saved outputs for {sum(c.id in saved for c in nb.cells)} code cells.')
