#!/usr/bin/env python3
"""Review XWOD's mixed weather category and save a CSV of decisions."""

import argparse
import csv
import random
import tkinter as tk
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import messagebox, ttk

from PIL import Image, ImageOps, ImageTk


LABELS = {
    "1": "sand_dust",
    "2": "haze_fog",
    "3": "uncertain_mixed",
    "4": "unsuitable",
}
FIELDS = ("image_path", "weather_label")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_candidates(root):
    paths = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.name.lower().startswith("dust_")
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.is_file()
    )
    random.Random(42).shuffle(paths)
    return paths


def load_review(path, candidates):
    if not path.exists():
        return {}
    reviews = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected CSV columns in {path}. Choose a new output file.")
        for row in reader:
            image_path = row["image_path"]
            label = row["weather_label"]
            if image_path not in candidates or label not in LABELS.values() or image_path in reviews:
                raise ValueError(f"Invalid review on CSV line {reader.line_num} in {path}.")
            reviews[image_path] = label
    return reviews


def save_review(path, reviews):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(reviews.items())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class Reviewer:
    def __init__(self, window, root, candidates, output, reviews, verify_label=None):
        self.window = window
        self.root = root
        self.candidates = candidates
        self.output = output
        self.reviews = reviews
        self.verify_label = verify_label
        self.position = -1
        self.current = None
        self.original = None
        self.preview = None

        window.title("XWOD weather review")
        window.geometry(f"{min(1100, window.winfo_screenwidth() - 80)}x"
                        f"{min(760, window.winfo_screenheight() - 110)}")
        self.status = ttk.Label(window, padding=10)
        self.status.pack(fill="x")
        self.canvas = tk.Canvas(window, background="#17191c", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10)
        self.canvas.bind("<Configure>", self.draw)

        controls = ttk.Frame(window, padding=10)
        controls.pack(fill="x")
        for key, label in LABELS.items():
            caption = label.replace("_", " / ").title()
            ttk.Button(controls, text=f"{key}  {caption}",
                       command=lambda value=label: self.record(value)).pack(side="left", padx=3)
            window.bind(key, lambda event, value=label: self.record(value))
        if verify_label:
            ttk.Button(controls, text="Space  Keep / Next", command=self.show_next).pack(side="left", padx=3)
            ttk.Button(controls, text="←  Previous", command=self.previous).pack(side="left", padx=3)
            window.bind("<space>", self.keep)
            window.bind("<Right>", self.keep)
            window.bind("<Left>", self.previous)
        else:
            ttk.Button(controls, text="← / ⌫  Undo", command=self.undo).pack(side="left", padx=3)
            window.bind("<Left>", self.undo)
            window.bind("<BackSpace>", self.undo)
        self.show_next()

    def show_next(self):
        if self.verify_label:
            self.position = min(self.position + 1, len(self.candidates))
            pending = self.candidates[self.position] if self.position < len(self.candidates) else None
            self.show(pending)
            return
        pending = next((path for path in self.candidates if path not in self.reviews), None)
        self.show(pending)

    def keep(self, _event):
        self.show_next()
        return "break"

    def previous(self, _event=None):
        if self.position > 0:
            self.position -= 1
            self.show(self.candidates[self.position])
        return "break"

    def show(self, image_path):
        self.current = image_path
        self.original = None
        self.image_error = ""
        if self.verify_label:
            category = self.verify_label.replace("_", " / ").title()
            if image_path is None:
                status = f"{category} review complete ({len(self.candidates)} images)"
            else:
                current_label = self.reviews[image_path].replace("_", " / ").title()
                status = f"{category} queue   {self.position + 1}/{len(self.candidates)}    {image_path}    Label: {current_label}"
        else:
            status = f"{len(self.reviews)}/{len(self.candidates)} reviewed    {image_path or 'Review complete'}"
        self.status.configure(text=status)
        if image_path is not None:
            try:
                with Image.open(self.root / image_path) as image:
                    self.original = ImageOps.exif_transpose(image).convert("RGB")
            except (OSError, ValueError) as error:
                self.image_error = f"Image could not be opened.\n{error}\nPress 4 to mark it unsuitable."
        self.draw()

    def draw(self, _event=None):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        self.canvas.delete("all")
        if self.original is None:
            self.preview = None
            message = self.image_error or f"Decisions saved to\n{self.output}"
            self.canvas.create_text(width / 2, height / 2, text=message, fill="white",
                                    justify="center", width=max(1, width - 24))
            return
        thumbnail = self.original.copy()
        thumbnail.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.preview = ImageTk.PhotoImage(thumbnail, master=self.window)
        self.canvas.create_image(width / 2, height / 2, image=self.preview)

    def persist(self, replacement):
        try:
            save_review(self.output, replacement)
        except OSError as error:
            messagebox.showerror("Could not save review", str(error), parent=self.window)
            return False
        self.reviews = replacement
        return True

    def record(self, label):
        if self.current is None or (self.original is None and label != "unsuitable"):
            return
        if self.reviews.get(self.current) == label or self.persist({**self.reviews, self.current: label}):
            self.show_next()

    def undo(self, _event=None):
        if not self.reviews:
            return
        replacement = self.reviews.copy()
        last = next(reversed(replacement))
        del replacement[last]
        if self.persist(replacement):
            self.show(last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the extracted XWOD folder")
    parser.add_argument("--output", type=Path,
                        help="CSV path. Reuse it to resume a review.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recheck-uncertain", type=Path, metavar="REVIEW_CSV",
                      help="Review only the images marked uncertain or mixed in this CSV.")
    mode.add_argument("--verify-label", choices=tuple(LABELS.values()),
                      help="Review one category and save corrections to the input CSV in place.")
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    default_output = "xwod_weather_recheck.csv" if args.recheck_uncertain else "xwod_weather_review.csv"
    if args.verify_label:
        default_output = "xwod_weather_final.csv"
    output = (args.output or Path(default_output)).expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Pass the extracted XWOD directory. Directory not found: {root}")
    if output.suffix.lower() != ".csv":
        parser.error("The output filename must end in .csv.")
    candidates = find_candidates(root)
    if not candidates:
        parser.error(f"No dust_* images found under {root}.")
    try:
        if args.recheck_uncertain:
            source = args.recheck_uncertain.expanduser().resolve()
            if not source.is_file():
                parser.error(f"Source review CSV not found: {source}")
            if source == output:
                parser.error("Use a separate output CSV for your second-pass decisions.")
            original_reviews = load_review(source, set(candidates))
            candidates = [path for path in candidates if original_reviews.get(path) == LABELS["3"]]
            if not candidates:
                parser.error(f"No uncertain or mixed entries found in {source}.")
        output.parent.mkdir(parents=True, exist_ok=True)
        reviews = load_review(output, set(candidates))
        if args.verify_label:
            if not output.is_file():
                parser.error(f"Review CSV not found: {output}")
            candidates = [path for path in candidates if reviews.get(path) == args.verify_label]
            if not candidates:
                parser.error(f"No {args.verify_label} entries found in {output}.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    window = tk.Tk()
    Reviewer(window, root, candidates, output, reviews, verify_label=args.verify_label)
    window.mainloop()


if __name__ == "__main__":
    main()
