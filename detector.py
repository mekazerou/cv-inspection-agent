"""
tools/detector.py

The CV "perception" capability. Pure computer vision -- no ML training
required, which keeps the pipeline reproducible from a fresh clone with
no downloaded model weights. Techniques used:

  - Grid/slot localization (fixed layout known from camera calibration)
  - Background subtraction + contour area -> presence/absence (missing)
  - HSV color-distance from a reference "known good" bolt color -> discoloration
  - Probabilistic Hough line detection inside each slot -> scratch
  - Centroid-offset from expected slot center -> misalignment

Output is a structured `Detection` object per slot -- never a bare print.
"""
from dataclasses import dataclass, asdict
from typing import List, Optional

import cv2
import numpy as np

GRID_ROWS, GRID_COLS = 3, 4
CELL_W, CELL_H = 160, 160
MARGIN = 40
BOLT_RADIUS = 45
REFERENCE_BOLT_BGR = np.array([90, 90, 95])  # "known good" bolt color
BOLT_COLOR = (90, 90, 95)
COLOR_DIST_THRESHOLD = 35.0
MIN_PRESENCE_AREA = 800          # px^2; below this -> treated as "missing"
MISALIGN_OFFSET_THRESHOLD = 20   # px centroid drift -> flagged misaligned


@dataclass
class Detection:
    slot: str
    center: tuple
    present: bool
    defect_type: str          # "none" | "missing" | "scratch" | "discoloration" | "misaligned"
    confidence: float
    bbox: Optional[tuple] = None  # (x, y, w, h)

    def to_dict(self):
        return asdict(self)


def _slot_center(row, col):
    cx = MARGIN + col * CELL_W + CELL_W // 2
    cy = MARGIN + row * CELL_H + CELL_H // 2
    return cx, cy


def _crop_slot(img, center, pad=BOLT_RADIUS + 15):
    cx, cy = center
    h, w = img.shape[:2]
    x1, y1 = max(cx - pad, 0), max(cy - pad, 0)
    x2, y2 = min(cx + pad, w), min(cy + pad, h)
    return img[y1:y2, x1:x2], (x1, y1)


def _reference_bolt_crop(pad=BOLT_RADIUS + 15, bg_color=(210, 205, 200)):
    """
    A 'golden template' crop of what a defect-free bolt looks like,
    centered the same way _crop_slot centers a real slot. Difference
    imaging against this template is a standard AOI (automated optical
    inspection) technique: it cancels out the bolt's own expected
    geometry (hex outline, center hole) so only genuine anomalies survive
    in the diff, instead of every geometric edge triggering as a "defect".
    """
    size = pad * 2
    ref = np.full((size, size, 3), bg_color, dtype=np.uint8)
    center = (pad, pad)
    pts = []
    for i in range(6):
        ang = np.deg2rad(60 * i)
        pts.append((int(center[0] + BOLT_RADIUS * np.cos(ang)),
                    int(center[1] + BOLT_RADIUS * np.sin(ang))))
    import cv2 as _cv2
    _cv2.fillPoly(ref, [np.array(pts, dtype=np.int32)], BOLT_COLOR)
    _cv2.circle(ref, center, BOLT_RADIUS // 3, (60, 60, 60), thickness=-1)
    _cv2.polylines(ref, [np.array(pts, dtype=np.int32)], True, (40, 40, 40), 2)
    return ref


_REFERENCE_CROP = _reference_bolt_crop()


def _detect_presence(crop):
    """Foreground pixel count vs. flat background -> is something there?
    Returns (present, bbox, area, contour) -- the contour lets callers
    sample color/position from the actual bolt shape, not just its
    bounding box (which includes background in the hex's corner gaps)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, None, 0.0, None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < MIN_PRESENCE_AREA:
        return False, None, 0.0, None
    # use convex hull of the largest contour -- fills in the center-hole
    # edge so the "inside the bolt" mask isn't ring-shaped
    hull = cv2.convexHull(largest)
    x, y, w, h = cv2.boundingRect(hull)
    return True, (x, y, w, h), area, hull


def _diff_against_reference(crop):
    """Absolute per-pixel diff against the golden template, thresholded."""
    ref = _REFERENCE_CROP
    if crop.shape != ref.shape:
        ref = cv2.resize(ref, (crop.shape[1], crop.shape[0]))
    diff = cv2.absdiff(crop, ref)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, diff_mask = cv2.threshold(diff_gray, 55, 255, cv2.THRESH_BINARY)
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return diff_mask


def _detect_scratch(crop):
    """
    A scratch shows up in the template-diff as a THIN, ELONGATED region
    (long relative to its width) -- unlike discoloration (a bulky,
    hex-shaped diff region) or misalignment (a bulky crescent-shaped
    diff region). Comparing against the golden template first means
    ordinary hex-outline edges (present in both crop and template)
    cancel out and never trigger this.
    """
    diff_mask = _diff_against_reference(crop)
    contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_conf = 0.0
    found = False
    for cnt in contours:
        if cv2.contourArea(cnt) < 15:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        length, thinness = max(rw, rh), min(rw, rh) + 1e-6
        aspect = length / thinness
        if length > 35 and aspect > 3.5 and thinness < 14:
            found = True
            best_conf = max(best_conf, min(aspect / 10.0, 1.0))
    return found, round(best_conf, 3)


def _detect_discoloration(crop, contour):
    """Mean color *inside the actual bolt contour* (not its bounding
    box, which includes background in the hex's corners) vs. reference."""
    if contour is None:
        return False, 0.0
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
    # erode slightly so we don't sample the dark outline stroke itself
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    pixels = crop[mask > 0]
    if pixels.size == 0:
        return False, 0.0
    mean_color = pixels.reshape(-1, 3).mean(axis=0)
    dist = float(np.linalg.norm(mean_color - REFERENCE_BOLT_BGR))
    is_discolored = dist > COLOR_DIST_THRESHOLD
    confidence = min(dist / (COLOR_DIST_THRESHOLD * 2), 1.0)
    return is_discolored, confidence


def _detect_misalignment(bbox, crop_origin, expected_center, pad):
    if bbox is None:
        return False, 0.0
    x, y, w, h = bbox
    actual_cx = crop_origin[0] + x + w / 2
    actual_cy = crop_origin[1] + y + h / 2
    expected_cx, expected_cy = expected_center
    offset = float(np.hypot(actual_cx - expected_cx, actual_cy - expected_cy))
    is_misaligned = offset > MISALIGN_OFFSET_THRESHOLD
    confidence = min(offset / (MISALIGN_OFFSET_THRESHOLD * 2), 1.0)
    return is_misaligned, confidence


def detect(img: np.ndarray) -> List[Detection]:
    """
    Run the full slot-level perception pass over a preprocessed tray image.
    Returns a list of structured Detection objects, one per expected slot.
    """
    detections = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            center = _slot_center(r, c)
            crop, origin = _crop_slot(img, center)
            present, bbox, area, contour = _detect_presence(crop)
            slot_name = f"r{r}c{c}"

            if not present:
                detections.append(Detection(
                    slot=slot_name, center=center, present=False,
                    defect_type="missing", confidence=0.9, bbox=None,
                ))
                continue

            is_scratch, scratch_conf = _detect_scratch(crop)
            is_discolored, color_conf = _detect_discoloration(crop, contour)
            is_misaligned, align_conf = _detect_misalignment(bbox, origin, center, BOLT_RADIUS + 15)

            # priority order when multiple signals fire: scratch > discoloration > misaligned
            if is_scratch:
                defect_type, conf = "scratch", scratch_conf
            elif is_discolored:
                defect_type, conf = "discoloration", color_conf
            elif is_misaligned:
                defect_type, conf = "misaligned", align_conf
            else:
                defect_type, conf = "none", 1.0 - max(scratch_conf, color_conf, align_conf)

            abs_bbox = None
            if bbox is not None:
                x, y, w, h = bbox
                abs_bbox = (origin[0] + x, origin[1] + y, w, h)

            detections.append(Detection(
                slot=slot_name, center=center, present=True,
                defect_type=defect_type, confidence=round(float(conf), 3),
                bbox=abs_bbox,
            ))
    return detections
