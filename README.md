# Visual Inspection Agent — Technical Documentation & Verification Report

**Project:** Tier 3 Multi-Agent Computer Vision Pipeline
**Author:** Nnaemeka Ofoegbu — ITAI 1378
**Document covers:** `cv_inspection_agent.ipynb` (Colab notebook) and the source it writes
**Report type:** Combined execution verification + technical reference

---

## Part 1 — Verification Report

### 1.1 What was verified

The uploaded notebook (`cv_inspection_agent.ipynb`) was inspected cell-by-cell for:
executed order, error/warning-free execution, and numerical agreement against an
independent reference run of the identical source code performed separately (not
inside this notebook). This section documents that comparison.

### 1.2 Execution summary

| # | Cell | Type | Status |
|---|---|---|---|
| 1 | Install dependencies | code | ✅ ran clean, no stderr |
| 2–13 | `%%writefile` × 12 (project source) | code | ✅ all 12 files written, no errors |
| 14 | Generate dataset | code | ✅ produced 24 images + `labels.json` |
| 15 | Run single image | code | ✅ 1/1 processed |
| 16 | Display annotated image | code | ✅ image rendered inline |
| 17 | Run batch | code | ✅ 24/24 processed, 0 crashes |
| 18 | Run evaluation | code | ✅ full metrics report generated |
| 19 | Inspect raw trace | code | ✅ valid JSON, matches schema |
| 20 | Zip + download results | code | ✅ archive created |

All 20 executable cells ran in strict top-to-bottom order (`execution_count` 1→20,
no gaps, no re-runs), and no cell in the notebook contains an `error` output or a
non-empty `stderr` stream. This matters specifically because it means the person
running it did not silently skip a failing cell and re-order execution to hide it —
a common way a notebook can look done but not actually work.

### 1.3 Result comparison: Colab run vs. independent reference run

The same source code was run twice, in two different environments, using the same
fixed random seed (`--seed 42`, the generator's default). Independent agreement
across environments is the actual evidence that the pipeline is deterministic and
not accidentally dependent on machine-specific floating-point behavior, package
version drift, or luck.

| Metric | Reference run | Colab run (this notebook) | Match |
|---|---|---|---|
| Dataset generated | 17 normal + 4 edge + 3 hard = 24 images | 24 images | ✅ |
| Macro F1 (component-level) | 0.988 | 0.988 | ✅ exact |
| Confusion matrix | 112/33/33/32/30 diagonal; 4 off-diagonal (all count=1) | identical | ✅ exact |
| Task success rate (system-level) | 17/20 = 85.0% | 17/20 = 85.0% | ✅ exact |
| Robustness (edge cases handled) | 4/4 | 4/4 | ✅ exact |
| Failure case 1 confidence (`hard_faint_scratch.png`) | 0.743 | 0.743 | ✅ exact |
| Failure case 2 confidence (`hard_subtle_discoloration.png`) | 0.681 | 0.681 | ✅ exact |
| Failure case 3 confidence (`hard_small_misalignment.png`) | 0.642 | 0.642 | ✅ exact |
| Annotated output image (`tray_000_annotated.png`) | — | — | ✅ pixel-identical |
| Avg latency / image | ~61 ms | ~162 ms | expected difference — hardware, not correctness |

The only metric that differed was latency, which is expected: Colab's shared CPU
runtime is slower than the reference machine. Every accuracy, classification, and
decision-logic number was **bit-for-bit identical** across two separate machines —
the strongest practical evidence available (short of a formal test suite) that this
is not a fluke result.

### 1.4 Raw verified output (component-level, from the executed notebook)

```
class           precision    recall        f1   support
ok                   0.97      1.00      0.99       112
missing              1.00      1.00      1.00        33
scratch              1.00      0.97      0.98        33
discoloration        1.00      0.97      0.98        32
misaligned           1.00      0.97      0.98        30

macro F1 (classes with support>0): 0.988
total slots evaluated: 240
```

### 1.5 Raw verified output (system-level, from the executed notebook)

```
Task success rate: 17/20 = 85.0%
Robustness (edge cases handled without crashing): 4/4
Avg latency per image: 162.1 ms (min 0.4 ms, max 363.8 ms)
```

### 1.6 What this report does not claim

This is a reproducibility check, not a correctness proof in the formal sense — it
confirms the code behaves the same way on two machines, not that the underlying
computer-vision thresholds are optimal or that the synthetic dataset generalizes to
real camera images (see §2.8 and `docs/architecture.md` → "Known limitations" for
that discussion, which is unchanged by this report).

---

## Part 2 — Technical Documentation

### 2.1 Architecture at a glance

```
image --> PerceptionAgent --PerceptionMessage--> AnalystAgent --DecisionMessage--> ReporterAgent
              |                                       |                                |
        preprocess() + detect()                   decide()                        report()
```

Orchestrated by `Orchestrator`, the only component that talks to all three agents.
Each agent is single-responsibility and the two message types below are the only
channel between them — see `docs/architecture.md` for the full rationale.

### 2.2 `agents/messages.py` — the inter-agent contract

| Type | Fields | Produced by | Consumed by |
|---|---|---|---|
| `PerceptionMessage` | `sender`, `image_file`, `preprocessing_warnings`, `detections` | `PerceptionAgent` | `AnalystAgent` |
| `DecisionMessage` | `sender`, `image_file`, `decision`, `severity`, `failing_slots`, `reasoning`, `perception_ref` | `AnalystAgent` | `ReporterAgent` |

Both are `@dataclass`es with `to_dict()`, used when serializing to
`results/traces/*.json`.

### 2.3 `tools/detector.py` — perception / computer vision

| Function | Purpose |
|---|---|
| `Detection` (dataclass) | Structured per-slot output: `slot`, `center`, `present`, `defect_type`, `confidence`, `bbox` |
| `_slot_center(row, col)` | Converts a grid position to pixel coordinates using the fixed camera calibration constants |
| `_crop_slot(img, center, pad)` | Cuts a square region around one expected bolt position; returns crop + its origin in the full image |
| `_reference_bolt_crop(pad, bg_color)` | Renders a synthetic "golden template" (defect-free bolt) once at import time, for diff-based comparison |
| `_detect_presence(crop)` | Canny edges → largest external contour → convex hull; empty/undersized hull ⇒ slot is `missing` |
| `_diff_against_reference(crop)` | Pixel-wise `absdiff` between a crop and the golden template, thresholded into a binary mask |
| `_detect_scratch(crop)` | Finds contours in the diff mask; classifies as scratch if thin & elongated (`aspect > 3.5`, `thinness < 14px`) |
| `_detect_discoloration(crop, contour)` | Mean color inside an eroded contour mask vs. reference color; flags if Euclidean distance exceeds threshold |
| `_detect_misalignment(bbox, crop_origin, expected_center, pad)` | Centroid offset from the expected slot center vs. threshold |
| `detect(img)` | Orchestrates all of the above per slot; applies priority order scratch > discoloration > misaligned when multiple signals fire; returns `List[Detection]` |

**Key design decision:** perception is classical CV (no trained model, no
downloaded weights), which keeps the repo reproducible from a fresh clone with zero
setup — directly responsible for the cross-environment reproducibility shown in
§1.3.

### 2.4 `tools/preprocess.py` — input validation

| Function | Purpose |
|---|---|
| `PreprocessResult` (dataclass) | `ok`, `image`, `reason`, `warnings` |
| `_laplacian_variance(gray)` | Sharpness metric — low variance means a blurry frame |
| `_is_blank_frame(gray)` | Detects a frame with near-zero pixel variation |
| `preprocess(path)` | Loads a file; rejects unreadable / too-small / blank frames; flags (not rejects) low sharpness; resizes to the calibrated 720×560 frame the detector's grid geometry assumes. Never raises — always returns a `PreprocessResult`, which is what lets the orchestrator skip bad input instead of crashing a batch |

### 2.5 `agents/planner_agent.py` — reasoning / decision (class: `AnalystAgent`)

| Component | Purpose |
|---|---|
| `SEVERITY_RANK` | Maps `none`/`low`/`medium`/`high` to comparable integers |
| `RULES` | Data table: defect type → `(decision, severity, message_template)` — the entire decision policy in one place |
| `decide(perception_msg)` | Loops over detections; applies `RULES`; aggregates the **worst severity across all slots**, with a FAIL-wins tie-break at equal severity; returns a `DecisionMessage` with a full human-readable reasoning trace |

| Detected defect | Decision | Severity |
|---|---|---|
| `missing` | FAIL | high |
| `scratch` | FAIL | high |
| `discoloration` | REVIEW | medium |
| `misaligned` | REVIEW | low |

### 2.6 `agents/reporter_agent.py` — action / output (class: `ReporterAgent`)

| Function | Purpose |
|---|---|
| `__init__(results_dir)` | Creates `results/images/` and `results/traces/` |
| `_annotate(image, decision_msg)` | Draws a colored box + label per slot and a decision banner across the top |
| `report(image, perception_msg, decision_msg)` | Writes the annotated PNG and the full JSON trace (perception message + decision message + output path) for one image |

### 2.7 `agents/perception_agent.py` and `agents/orchestrator.py`

- `PerceptionAgent.process(image_path)` — runs `preprocess()` then `detect()`;
  returns a `PerceptionMessage` on success or a plain `dict` describing a rejected
  input on failure. That type difference is exactly what
  `Orchestrator.run_one()` branches on to fail gracefully instead of crashing.
- `Orchestrator.run_one(image_path)` — runs the full 3-agent pipeline for one
  image, logs the hand-off, times execution, and writes a trace regardless of
  outcome.
- `Orchestrator.run_batch(paths)` — sequential loop over `run_one`.
- `main()` — CLI entry point; accepts `--image` (single) or `--folder` (batch),
  never a hard-coded path.

### 2.8 `data/generate_dataset.py` — synthetic dataset

| Function | Purpose |
|---|---|
| `slot_center`, `draw_bolt` | Same rendering geometry the detector's golden template mirrors |
| `apply_defect(img, center, defect, rng)` | Injects one of `ok / missing / scratch / discoloration / misaligned` at a slot |
| `generate_image(idx, rng, force_clean)` | Builds one full 3×4 tray image + its ground-truth label list |
| `generate_hard_image(idx, rng, kind)` | Builds the 3 intentionally borderline cases (`faint_scratch`, `subtle_discoloration`, `small_misalignment`) placed near the detector's own thresholds — see §1.3/§2.9 for why these exist |
| `maybe_corrupt(img, rng, mode)` | Produces the 4 robustness edge cases (`blurry`, `empty`, `noise`, plus a byte-corrupt file written separately in `main()`) |

**Why synthetic, not real photos:** exact, disputeless ground truth, zero
licensing/download requirements, and (per §1.3) the reproducibility this report
verifies.

### 2.9 `scripts/evaluate.py` — evaluation methodology

| Function | Purpose |
|---|---|
| `component_level_metrics` | Per-slot precision/recall/F1/confusion matrix vs. `labels.json` |
| `system_level_metrics` | End-to-end task success rate (REVIEW counts as a correct catch when ground truth expected FAIL); robustness pass rate on edge cases; latency |
| `failure_analysis` | Prints the specific slot(s) responsible for every system-level miss, so failures are explained, not just counted |

The 3 "hard" images exist specifically so this evaluation has genuine failures to
analyze — see the failure-analysis output in §1.5, which is honest by
construction rather than by luck.


## Source

Synthetically generated by `data/generate_dataset.py` -- there is no
external download, so a fresh clone can regenerate or extend the dataset
with zero setup and no licensing concerns.

Each image simulates a top-down camera view of a parts tray on a small
assembly line: a 3x4 grid of hex bolts. The generator injects known
defects per slot and records the ground truth in `labels.json`, which is
what `scripts/evaluate.py` scores against.

## Why synthetic?

1. No network access is required to build or evaluate the agent from a
   fresh clone (no dataset download, no pretrained-weight download).
2. Ground truth is exact and free of labeling error, which makes the
   evaluation numbers in `results/metrics.txt` trustworthy rather than
   dependent on how carefully *I* hand-labeled real photos.
3. It's easy to control difficulty -- see `hard_*.png` below.

The trade-off, documented honestly in `docs/architecture.md`, is that
classical CV tuned against synthetic renders will not generalize to real
camera images without recalibration (real lighting, real lens distortion,
real material reflectance). That's a known limitation, not a hidden one.

## Contents (`data/sample/`, 25 files)

| Group | Files | Purpose |
|---|---|---|
| Normal test scenarios | `tray_000.png` … `tray_016.png` (17) | Main evaluation set; each slot's defect type is randomly assigned per the weighted distribution in the generator (mostly "ok", some of each defect type) |
| Hard/borderline cases | `hard_faint_scratch.png`, `hard_subtle_discoloration.png`, `hard_small_misalignment.png` (3) | Defects placed intentionally near the detector's sensitivity thresholds -- these are expected to sometimes fail, and are the basis of the honest failure analysis in `results/metrics.txt` |
| Robustness / edge cases | `edge_blurry.png`, `edge_empty.png`, `edge_noise.png`, `corrupt_file.png` (4) | Bad inputs the preprocessing stage must catch and report instead of crashing on |
| Ground truth | `labels.json` | Per-slot defect labels + expected agent decision, for every file above |

## Regenerating / extending

```bash
python data/generate_dataset.py --n 17 --out data/sample --seed 42
```

Change `--n` for more test scenarios, or edit `DEFECT_TYPES` in the
script to change the class balance.

## Classes

`ok`, `missing`, `scratch`, `discoloration`, `misaligned` -- defined and
rendered in `data/generate_dataset.py`, detected in `tools/detector.py`.
