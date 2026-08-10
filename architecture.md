# Agent Architecture

## Overview

```
        ┌──────────────┐      ┌──────────────────┐      ┌────────────────┐
 image  │  Perception  │ PerceptionMessage │  Analyst   │ DecisionMessage │  Reporter  │
 -----> │    Agent     │ -----------------> │   Agent    │ --------------> │   Agent    │
 file/  │              │                    │            │                 │            │
 folder │ preprocess() │                    │ decide()   │                 │ report()   │
        │ detect()     │                    │            │                 │            │
        └──────────────┘                    └────────────┘                 └────────────┘
              │                                    │                             │
              v                                    v                             v
        structured                          PASS / FAIL /                 results/images/
        detections                          REVIEW +                      results/traces/
        (per slot)                          reasoning trace
```

Orchestrated by `agents/orchestrator.py`, which is the only component
that talks to all three agents. It owns Stage 1 (input ingestion) and
logs every agent-to-agent handoff to `results/handoff_log.json`.

## Why this is Tier 3 (true multi-agent), not one script

Each agent owns exactly one pipeline responsibility and cannot see or
modify the others' internal state -- they only exchange the two typed
messages defined in `agents/messages.py`:

| Agent | File | Owns | Does NOT do |
|---|---|---|---|
| `PerceptionAgent` | `agents/perception_agent.py` | Preprocessing + CV detection | Never decides pass/fail |
| `AnalystAgent` | `agents/planner_agent.py` | Rule-based decision-making | Never touches pixels or writes files |
| `ReporterAgent` | `agents/reporter_agent.py` | Rendering + persistence | Never re-evaluates the decision |

Swapping any one agent's internals (e.g. replacing the classical
detector with a trained model, or the rule engine with an LLM
tool-calling loop) requires no changes to the other two agents, because
the message contracts are fixed. That decoupling -- not just "having
multiple files" -- is what makes this a multi-agent system per the
assignment's Tier 3 definition.

## Message schema (defined protocol, per the Tier 3 requirement)

```python
# PerceptionAgent -> AnalystAgent
PerceptionMessage(
    sender: str,
    image_file: str,
    preprocessing_warnings: list[str],
    detections: list[dict],   # [{slot, center, present, defect_type, confidence, bbox}, ...]
)

# AnalystAgent -> ReporterAgent
DecisionMessage(
    sender: str,
    image_file: str,
    decision: str,             # "PASS" | "FAIL" | "REVIEW"
    severity: str,              # "none" | "low" | "medium" | "high"
    failing_slots: list[dict],
    reasoning: list[str],       # human-readable WHY, one line per flagged slot
    perception_ref: dict,       # full detections, carried through for the report/trace
)
```

Both are `@dataclass`es with a `to_dict()` used when writing
`results/traces/*_trace.json`, so every handoff is inspectable after the
fact, not just at runtime.

## Required pipeline stages -- where each lives

| # | Stage | Implementation |
|---|---|---|
| 1 | Input Ingestion | `agents/orchestrator.py` `main()` -- accepts `--image` (single) or `--folder` (batch); never a hard-coded path |
| 2 | Preprocessing | `tools/preprocess.py` -- rejects unreadable files, too-small images, blank frames; flags low-sharpness; normalizes size |
| 3 | Perception (CV) | `tools/detector.py` -- outputs a list of typed `Detection` objects, never loose prints |
| 4 | Reasoning / Decision | `agents/planner_agent.py` -- explicit `RULES` table maps each defect type to a decision + severity + human-readable reasoning string |
| 5 | Action / Output | `agents/reporter_agent.py` -- annotated PNG to `results/images/`, JSON trace to `results/traces/` |
| 6 | Logging / Traceability | Every run's full pipeline (perception message + decision message + output path) is saved as one JSON trace per image; agent-to-agent handoffs are additionally logged in `results/handoff_log.json` |

## Perception approach: classical CV, not a trained model

The detector (`tools/detector.py`) uses:

1. **Presence detection** -- Canny edge detection + convex hull of the
   largest external contour per expected slot region. An empty/near-empty
   hull area below `MIN_PRESENCE_AREA` means the slot is flagged `missing`.
2. **Golden-template diff imaging** -- a reference "defect-free" bolt is
   rendered in memory once at import time (same geometry as the dataset
   generator) and diffed pixel-wise against each detected slot. This is a
   real AOI (Automated Optical Inspection) technique: it cancels out the
   bolt's own expected geometry (hex outline, center hole), so ordinary
   edges never trigger a false defect -- only genuine anomalies survive
   in the diff.
3. **Scratch** = a thin, elongated (`aspect > 3.5`, `thinness < 14px`)
   contour in the diff mask.
4. **Discoloration** = mean color inside the bolt's contour mask (eroded
   slightly to avoid the dark outline stroke) deviating from the
   reference color by more than `COLOR_DIST_THRESHOLD`.
5. **Misalignment** = the detected contour's centroid drifting more than
   `MISALIGN_OFFSET_THRESHOLD` px from the expected slot center.

**Why classical CV instead of a trained model (e.g. YOLO/CNN):** this
keeps the repo reproducible from a fresh clone with zero downloaded
weights and zero training data licensing questions, per the capstone's
"runs from a fresh clone" and "no giant files" requirements. The
trade-off (documented honestly, not hidden) is that these thresholds are
calibrated against this project's synthetic dataset and would need
recalibration -- or replacement with a trained model -- against real
camera images with real lighting variance. See "Known limitations" below
and `README.md` → Future Improvements.

## Decision policy (Analyst Agent)

| Detected defect | Decision | Severity | Rationale |
|---|---|---|---|
| `missing` | FAIL | high | Line stoppage risk -- a slot with no part cannot ship |
| `scratch` | FAIL | high | Quality reject -- visible surface defect |
| `discoloration` | REVIEW | medium | Could be a real defect (wrong part, oxidation) or a lighting artifact -- routed to a human rather than auto-rejected |
| `misaligned` | REVIEW | low | May self-correct on the next line cycle; flagged, not auto-failed |

An image's overall decision is the worst decision across its slots
(FAIL > REVIEW > PASS). This threshold-based design is intentionally
simple and fully inspectable -- see "Key Learnings" in `README.md` for
why a rule table was chosen over an LLM-based decision step for this
tier.

## Known limitations (honest, not hidden)

- Thresholds are calibrated to this project's rendered dataset. Real
  photographs would need new calibration (lighting normalization,
  possibly a learned color-constancy step).
- The slot grid is fixed/calibrated, not detected per-frame -- a real
  deployment would need marker-based or learned grid localization so the
  camera can move or the tray can be misplaced.
- Three defect types (faint scratch, subtle discoloration, small
  misalignment) are, by design, near the detection thresholds and are
  sometimes missed -- see `results/metrics.txt` for the honest numbers
  and analysis of exactly which cases fail and why.
