#!/usr/bin/env python3
"""Step 4: interactive clear-scene screening of val6_all images.

Shows each candidate image with its ground-truth boxes; one key press records a decision
to screening.csv (saved after every key, so you can quit and resume any time).

Candidates (default): RGB images in val6_all with >=1 non-crowd vehicle
(car/truck/bus/motorcycle/bicycle). Use --all to screen every val6_all image.

Keys
  y  keep
  1  reject: indoor
  2  reject: night / dark
  3  reject: not a traffic/street scene
  4  reject: targets too small / heavily occluded
  5  reject: poor quality (blur, B&W-ish, heavy filter) or already bad weather
  n  reject: other
  u  undo (go back one image)
  q  quit (progress is already saved)

Usage
  python scripts/screen_scenes.py
  python scripts/screen_scenes.py --preview 5   # render 5 frames to PNG without a window (for checking)
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

VEHICLE_IDS = {2, 3, 4, 5, 6}  # project ids: car, truck, bus, motorcycle, bicycle
REASONS = {
    ord("y"): ("y", "keep"),
    ord("1"): ("n", "indoor"),
    ord("2"): ("n", "night_dark"),
    ord("3"): ("n", "not_traffic"),
    ord("4"): ("n", "targets_small_occluded"),
    ord("5"): ("n", "poor_quality_or_weather"),
    ord("n"): ("n", "other"),
}
# BGR colours per project id
COLOURS = {1: (60, 180, 75), 2: (230, 50, 50), 3: (0, 140, 255), 4: (200, 0, 200), 5: (255, 200, 0), 6: (0, 220, 220)}
FIELDS = ["image_id", "file_name", "keep", "reason", "n_vehicles", "classes", "decided_at"]
HELP = "y keep | 1 indoor  2 night  3 not-traffic  4 small/occluded  5 quality/weather  n other | u undo  q quit"


def load_candidates(ann_path: Path, report_path: Path, use_all: bool):
    d = json.loads(ann_path.read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    non_rgb = set()
    if report_path.exists():
        non_rgb = set(json.loads(report_path.read_text()).get("val6_all", {}).get("non_rgb_image_ids", []))
    cands = []
    for im in sorted(d["images"], key=lambda i: i["id"]):
        if im["id"] in non_rgb:
            continue
        a = anns.get(im["id"], [])
        n_veh = sum(1 for x in a if not x["iscrowd"] and x["category_id"] in VEHICLE_IDS)
        if use_all or n_veh > 0:
            cands.append((im, a, n_veh))
    return cands, names


def render(img_path: Path, anns, names, header: str, max_w=1280, max_h=820):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)  # BGR uint8
    if img is None:
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, "COULD NOT READ IMAGE", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 2.0)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    for a in anns:
        x, y, bw, bh = (v * s for v in a["bbox"])
        c = COLOURS.get(a["category_id"], (255, 255, 255))
        p1, p2 = (int(x), int(y)), (int(x + bw), int(y + bh))
        cv2.rectangle(img, p1, p2, c, 1 if a["iscrowd"] else 2, lineType=cv2.LINE_AA)
        label = names[a["category_id"]] + (" (crowd)" if a["iscrowd"] else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(int(y), th + 4)
        cv2.rectangle(img, (int(x), ty - th - 4), (int(x) + tw + 4, ty), c, -1)
        cv2.putText(img, label, (int(x) + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    bar = np.full((54, img.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, header, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, HELP, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def load_decisions(path: Path):
    if not path.exists():
        return {}
    with path.open() as f:
        return {int(r["image_id"]): r for r in csv.DictReader(f)}


def save_decisions(path: Path, decisions: dict):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(decisions):
            w.writerow(decisions[k])
    tmp.replace(path)  # atomic: a crash never leaves a half-written CSV


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", type=Path, default=Path("data/processed/coco6/val6_all.json"))
    ap.add_argument("--img-root", type=Path, default=Path("data/raw/coco/val2017"))
    ap.add_argument("--report", type=Path, default=Path("data/processed/coco6/report.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/coco6/screening.csv"))
    ap.add_argument("--all", action="store_true", help="screen all val6_all images, not only vehicle ones")
    ap.add_argument("--preview", type=int, default=0, help="write N rendered frames to PNG and exit (no window)")
    args = ap.parse_args()

    cands, names = load_candidates(args.ann, args.report, args.all)
    decisions = load_decisions(args.out)

    if args.preview:
        out_dir = args.out.parent / "screen_preview"
        out_dir.mkdir(parents=True, exist_ok=True)
        for im, a, _ in cands[: args.preview]:
            frame = render(args.img_root / im["file_name"], a, names, f"preview  id={im['id']}")
            cv2.imwrite(str(out_dir / f"{im['id']}.png"), frame)
        print(f"wrote {min(args.preview, len(cands))} previews to {out_dir}")
        return

    todo = [c for c in cands if c[0]["id"] not in decisions]
    print(f"{len(cands)} candidates, {len(decisions)} already decided, {len(todo)} to go -> {args.out}")
    if not todo:
        return

    win = "screen_scenes"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    history = []  # image ids decided in this session, for undo
    i = 0
    while i < len(todo):
        im, a, n_veh = todo[i]
        kept = sum(1 for r in decisions.values() if r["keep"] == "y")
        header = f"[{len(decisions)}/{len(cands)} decided, {kept} kept]  id={im['id']}  vehicles={n_veh}"
        cv2.imshow(win, render(args.img_root / im["file_name"], a, names, header))
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("u"):
            if history:
                decisions.pop(history.pop(), None)
                save_decisions(args.out, decisions)
                i -= 1
            continue
        if key not in REASONS:
            continue
        keep, reason = REASONS[key]
        decisions[im["id"]] = {
            "image_id": im["id"],
            "file_name": im["file_name"],
            "keep": keep,
            "reason": reason,
            "n_vehicles": n_veh,
            "classes": ";".join(sorted({names[x["category_id"]] for x in a if not x["iscrowd"]})),
            "decided_at": datetime.now().isoformat(timespec="seconds"),
        }
        save_decisions(args.out, decisions)
        history.append(im["id"])
        i += 1
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    kept = sum(1 for r in decisions.values() if r["keep"] == "y")
    print(f"saved {len(decisions)} decisions ({kept} kept) -> {args.out}")


if __name__ == "__main__":
    main()
