# AI Usage Log

Per the course policy ("Can I use AI tools? Yes, with attribution and
understanding... your AI usage log must be honest and detailed"), this
log documents how AI (Claude, Anthropic) was used while building this
repository.

**Read this before submitting:** the sections marked `>> YOUR INPUT
NEEDED <<` below are placeholders. Claude generated the factual record
of what it did, but the reflection on what *you* learned, what you'd
explain differently, and your honest percentage breakdown has to come
from you -- that's the actual point of this log, and the instructor can
tell the difference between a genuine reflection and a generic one.
Also: re-read every file in `agents/` and `tools/` before submitting.
You are required to be able to explain any line of it.

## Tools used

- Claude (Anthropic), in a chat session with code execution, used to
  design and generate the full repository.

## What Claude generated

- Project structure and all files under `agents/`, `tools/`, `data/`,
  `scripts/`, `docs/`, matching the repo layout required by the
  assignment guide.
- The synthetic dataset generator (`data/generate_dataset.py`) and the
  dataset itself.
- The classical-CV detector (`tools/detector.py`), including the
  golden-template-diff approach to scratch detection, after an initial
  version (plain Hough-line-on-Canny-edges) produced too many false
  positives (it was triggering on the hex bolt's own outline edges, not
  just real scratches) and had to be redesigned.
- The preprocessing/validation module (`tools/preprocess.py`).
- The three agents and orchestrator (`agents/`), and the inter-agent
  message schema (`agents/messages.py`).
- The evaluation script (`scripts/evaluate.py`) and this repo's
  `docs/architecture.md`, `data/README.md`, `models/README.md`, and the
  initial draft of `README.md`.

## Debugging process (for transparency)

The detector went through multiple iterations before the evaluation
numbers in `results/metrics.txt` were trustworthy:

1. First version used generic Canny+Hough line detection per slot for
   scratch detection -- it flagged nearly every slot as "scratch"
   because ordinary hex-bolt edges are also lines.
2. Second version tried color-saturation-based line detection -- still
   over-triggered.
3. Final version diffs each slot against a golden (defect-free)
   template image before running any edge/line detection, so expected
   geometry cancels out and only real anomalies remain. This is a
   standard AOI (Automated Optical Inspection) technique.
4. A similar issue existed in discoloration detection: sampling color
   from a bounding box (which includes background in the hex shape's
   corners) rather than the actual contour mask -- fixed by sampling
   only inside an eroded convex-hull mask.
5. The dataset was deliberately extended with 3 "hard" borderline cases
   after an initial evaluation run scored a suspicious 100% -- a
   detector that's never tested near its own thresholds hasn't really
   been evaluated.

## >> YOUR INPUT NEEDED <<

Fill in before submitting:

### Understanding check
For each file below, write 1-2 sentences in your own words on what it
does and why it's designed that way. If you can't, re-read it (or ask
Claude to walk through it with you) until you can -- you may be asked
to explain any of this in person.
- `tools/detector.py`:
- `agents/planner_agent.py`:
- `agents/orchestrator.py`:

### What you'd do differently
-

### Rough attribution (your honest estimate)
- Architecture/design decisions: ____% you / ____% AI-suggested
- Code written vs. AI-generated-then-reviewed-by-you: ____%
- Debugging/tuning (e.g. the detector iterations above) done by you
  vs. by Claude: ____%

### What you personally learned
-
