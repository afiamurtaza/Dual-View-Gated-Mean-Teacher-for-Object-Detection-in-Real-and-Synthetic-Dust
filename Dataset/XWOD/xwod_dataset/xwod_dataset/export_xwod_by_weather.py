#!/usr/bin/env python3
"""Copy reviewed XWOD image and annotation pairs into weather folders."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from review_xwod import find_candidates, load_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing the original splits")
    parser.add_argument("review_csv", type=Path, help="Final weather review CSV")
    parser.add_argument("output", type=Path, help="New directory for the sorted copies")
    args = parser.parse_args()

    source = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"Dataset directory not found: {source}")
    if output.exists() or output.is_relative_to(source):
        parser.error("Choose a new output directory outside the source dataset.")

    paths = set(find_candidates(source))
    try:
        reviews = load_review(args.review_csv.expanduser(), paths)
        if not paths or set(reviews) != paths:
            parser.error("The review CSV must contain one label for every dust image in the dataset.")

        pairs = []
        for image, label in reviews.items():
            relative_image = Path(image)
            if len(relative_image.parts) != 3 or relative_image.parts[1] != "images":
                parser.error(f"Expected a split/images/filename path: {image}")
            split = relative_image.parts[0]
            annotation = Path(split, "labels", relative_image.with_suffix(".txt").name)
            if not (source / annotation).is_file():
                parser.error(f"Matching annotation is missing: {annotation}")
            pairs.append((label, relative_image, annotation))

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".xwod-export-", dir=output.parent) as temporary:
            staging = Path(temporary) / "sorted"
            for label, image, annotation in pairs:
                for relative_path in (image, annotation):
                    destination = staging / label / relative_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    copy2(source / relative_path, destination)
            staging.rename(output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for label, count in sorted(Counter(reviews.values()).items()):
        print(f"{label}: {count} image and annotation pairs")
    print(f"Exported to {output}")


if __name__ == "__main__":
    main()
