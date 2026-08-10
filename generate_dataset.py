"""
Synthetic dataset generator for the Visual Inspection Agent.

Simulates a top-down camera view of a parts tray on a production line:
a 4x3 grid of hex bolts. Each generated image gets a *known* ground-truth
label per slot (ok / missing / scratch / discoloration / misaligned),
which lets us compute real precision/recall/accuracy for evaluation
instead of guessing.

Run:
    python data/generate_dataset.py --n 20 --out data/sample
"""
import argparse
import json
import os
import random

import cv2
import numpy as np

GRID_ROWS, GRID_COLS = 3, 4
CELL_W, CELL_H = 160, 160
MARGIN = 40
IMG_W = MARGIN * 2 + GRID_COLS * CELL_W
IMG_H = MARGIN * 2 + GRID_ROWS * CELL_H
BOLT_RADIUS = 45
BOLT_COLOR = (90, 90, 95)       # BGR: expected steel-grey bolt color
BG_COLOR = (210, 205, 200)      # BGR: light tray background
DEFECT_TYPES = ["ok", "ok", "ok", "missing", "scratch", "discoloration", "misaligned"]
# weighted so most slots are "ok" (realistic inspection ratio)


def slot_center(row, col):
    cx = MARGIN + col * CELL_W + CELL_W // 2
    cy = MARGIN + row * CELL_H + CELL_H // 2
    return cx, cy


def draw_bolt(img, center, radius=BOLT_RADIUS, color=BOLT_COLOR):
    cx, cy = center
    # hex head
    pts = []
    for i in range(6):
        ang = np.deg2rad(60 * i)
        pts.append((int(cx + radius * np.cos(ang)), int(cy + radius * np.sin(ang))))
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], color)
    cv2.circle(img, (cx, cy), radius // 3, (60, 60, 60), thickness=-1)
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], True, (40, 40, 40), 2)


def apply_defect(img, center, defect, rng):
    cx, cy = center
    if defect == "ok":
        draw_bolt(img, center)
    elif defect == "missing":
        pass  # leave empty slot -> background only
    elif defect == "scratch":
        draw_bolt(img, center)
        # a bright/red scratch line across the bolt head
        x1 = cx - BOLT_RADIUS + rng.integers(-5, 5)
        y1 = cy - BOLT_RADIUS + rng.integers(-5, 5)
        x2 = cx + BOLT_RADIUS + rng.integers(-5, 5)
        y2 = cy + BOLT_RADIUS + rng.integers(-5, 5)
        cv2.line(img, (x1, y1), (x2, y2), (30, 30, 220), 4)  # BGR red-ish
    elif defect == "discoloration":
        # wrong-colored bolt (e.g. rust / oxidized / wrong part)
        draw_bolt(img, center, color=(40, 90, 160))  # BGR orange/rust
    elif defect == "misaligned":
        offset = rng.choice([-1, 1]) * rng.integers(28, 40)
        draw_bolt(img, (cx + offset, cy + offset // 2))
    return img


def generate_image(idx, rng, force_clean=False):
    img = np.full((IMG_H, IMG_W, 3), BG_COLOR, dtype=np.uint8)
    # subtle background texture/noise so it isn't a flat CV-unit-test image
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    labels = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            center = slot_center(r, c)
            defect = "ok" if force_clean else rng.choice(DEFECT_TYPES)
            apply_defect(img, center, defect, rng)
            labels.append({
                "slot": f"r{r}c{c}",
                "center": center,
                "ground_truth": defect,
            })
    return img, labels


def generate_hard_image(idx, rng, kind):
    """
    Borderline / near-threshold defects, deliberately harder than the
    main set. These exist so evaluation has real, honestly-documented
    failure cases instead of a suspiciously perfect scorecard -- a
    detector that only ever sees easy, well-separated defects hasn't
    been evaluated, it's been flattered.
    """
    img = np.full((IMG_H, IMG_W, 3), BG_COLOR, dtype=np.uint8)
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    labels = []
    target_slot = (1, 1)  # r1c1, keep it simple: one hard defect per image
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            center = slot_center(r, c)
            if (r, c) != target_slot:
                draw_bolt(img, center)
                labels.append({"slot": f"r{r}c{c}", "center": center, "ground_truth": "ok"})
                continue

            cx, cy = center
            if kind == "faint_scratch":
                draw_bolt(img, center)
                # short, low-contrast scratch -- near the detection floor
                x1, y1 = cx - 12, cy - 4
                x2, y2 = cx + 12, cy + 4
                cv2.line(img, (x1, y1), (x2, y2), (70, 70, 140), 2)
                gt = "scratch"
            elif kind == "subtle_discoloration":
                # color nudged only slightly off-reference -- realistic
                # sensor/lighting drift, not an obviously wrong part
                draw_bolt(img, center, color=(75, 100, 118))
                gt = "discoloration"
            elif kind == "small_misalignment":
                # offset intentionally placed just under the detector's
                # MISALIGN_OFFSET_THRESHOLD (20px)
                draw_bolt(img, (cx + 13, cy + 6))
                gt = "misaligned"
            else:
                draw_bolt(img, center)
                gt = "ok"

            labels.append({"slot": f"r{r}c{c}", "center": center, "ground_truth": gt})
    return img, labels


def maybe_corrupt(img, rng, mode):
    """Robustness-test variants: blurry / empty / noise-only inputs."""
    if mode == "blurry":
        return cv2.GaussianBlur(img, (25, 25), 12)
    if mode == "empty":
        return np.full_like(img, BG_COLOR)
    if mode == "noise":
        return (rng.integers(0, 255, img.shape)).astype(np.uint8)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=17, help="number of normal test images")
    ap.add_argument("--out", type=str, default="data/sample")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    manifest = []
    for i in range(args.n):
        img, labels = generate_image(i, rng)
        fname = f"tray_{i:03d}.png"
        cv2.imwrite(os.path.join(args.out, fname), img)
        has_defect = any(l["ground_truth"] != "ok" for l in labels)
        manifest.append({
            "file": fname,
            "labels": labels,
            "expected_decision": "FAIL" if has_defect else "PASS",
        })

    # a handful of intentionally hard/borderline cases -- real evaluation
    # material, not just easy wins (see generate_hard_image docstring)
    for j, kind in enumerate(["faint_scratch", "subtle_discoloration", "small_misalignment"]):
        img, labels = generate_hard_image(200 + j, rng, kind)
        fname = f"hard_{kind}.png"
        cv2.imwrite(os.path.join(args.out, fname), img)
        manifest.append({
            "file": fname,
            "labels": labels,
            "expected_decision": "FAIL",
        })

    # a few robustness/edge-case inputs (bad inputs the pipeline must handle gracefully)
    clean_img, clean_labels = generate_image(999, rng, force_clean=True)
    for mode in ["blurry", "empty", "noise"]:
        fname = f"edge_{mode}.png"
        corrupted = maybe_corrupt(clean_img.copy(), rng, mode)
        cv2.imwrite(os.path.join(args.out, fname), corrupted)
        manifest.append({
            "file": fname,
            "labels": None,
            "expected_decision": "EDGE_CASE",
            "edge_case_type": mode,
        })

    # one corrupt/truncated "file" to test preprocessing error handling
    bad_path = os.path.join(args.out, "corrupt_file.png")
    with open(bad_path, "wb") as f:
        f.write(b"not a real png file")
    manifest.append({
        "file": "corrupt_file.png",
        "labels": None,
        "expected_decision": "EDGE_CASE",
        "edge_case_type": "corrupt_file",
    })

    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {args.n} normal images + 4 edge cases in {args.out}/")
    print(f"Ground truth manifest: {args.out}/labels.json")


if __name__ == "__main__":
    main()
