"""
tools/preprocess.py

Pipeline Stage 2: Preprocessing / validation.

Every image must pass through here before perception. This is what makes
the agent robust to bad inputs instead of crashing on them (see
"Robustness" in the evaluation guide).
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

EXPECTED_MIN_SIZE = (200, 150)   # (w, h) below this, reject as too small
BLUR_VARIANCE_THRESHOLD = 30.0   # Laplacian variance below this -> "too blurry"


@dataclass
class PreprocessResult:
    ok: bool
    image: Optional[np.ndarray]
    reason: str            # "ok" | "unreadable" | "too_small" | "too_blurry" | "empty_frame"
    warnings: list


def _laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _is_blank_frame(gray: np.ndarray) -> bool:
    return float(np.std(gray)) < 3.0


def preprocess(path: str) -> PreprocessResult:
    """
    Load, validate, and normalize a single image file.
    Never raises -- always returns a PreprocessResult so the agent can log
    and skip bad inputs instead of crashing mid-batch.
    """
    warnings = []
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return PreprocessResult(ok=False, image=None, reason="unreadable", warnings=warnings)

    h, w = img.shape[:2]
    if w < EXPECTED_MIN_SIZE[0] or h < EXPECTED_MIN_SIZE[1]:
        return PreprocessResult(ok=False, image=None, reason="too_small", warnings=warnings)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if _is_blank_frame(gray):
        return PreprocessResult(ok=False, image=None, reason="empty_frame", warnings=warnings)

    blur_score = _laplacian_variance(gray)
    if blur_score < BLUR_VARIANCE_THRESHOLD:
        # Not a hard reject -- flag it, since a real inspection line still
        # wants a decision (even if low-confidence) rather than silence.
        warnings.append(f"low_sharpness (laplacian_var={blur_score:.1f})")

    # Normalize size to the calibrated camera frame the slot-grid geometry
    # in tools/detector.py was calibrated against (MARGIN=40, CELL=160x160,
    # GRID=3x4 -> 720x560). Keeping this in sync with detector.py is what
    # lets fixed-slot detection work; a real deployment would instead do
    # marker-based grid localization per frame.
    target_w, target_h = 720, 560
    if (w, h) != (target_w, target_h):
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        warnings.append(f"resized_from=({w}x{h})")

    return PreprocessResult(ok=True, image=img, reason="ok", warnings=warnings)
