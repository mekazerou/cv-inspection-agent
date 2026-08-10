# AI Usage Log
## Tools used

- Claude (Anthropic), in a chat session with code execution, used to
  generate repository structures.

## What Claude generated


- The classical-CV detector (`tools/detector.py`), including the
  golden-template-diff approach to scratch detection, after an initial
  version (plain Hough-line-on-Canny-edges) produced too many false
  positives (it was triggering on the hex bolt's own outline edges, not
  just real scratches) and had to be redesigned.
- The preprocessing/validation module (`tools/preprocess.py`).
- The three agents and orchestrator (`agents/`), and the inter-agent
  message schema (`agents/messages.py`).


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



### Understanding check
tools/detector.py:

This file performs the visual inspection itself. It divides the calibrated
image into the expected tray slots and uses classical computer-vision methods
to determine whether a part is present and whether it has a scratch,
discoloration, or misalignment. It returns structured Detection objects with
the slot, defect type, confidence, and other information instead of printing
unstructured results.

agents/planner_agent.py:

This file contains the reasoning stage of the system. It does not inspect
pixels; instead, it takes the detections produced by the perception agent and
uses an explicit rule table to determine whether the tray should receive a
PASS, FAIL, or REVIEW decision and what severity should be assigned.

agents/orchestrator.py:

This file coordinates the three agents. It accepts a single image or a folder
of images, sends each input through perception and reasoning, passes the
result to the reporter, and records the agent-to-agent handoffs so the run can
be inspected afterward.




### What you'd do differently

For a future version, I would make the computer-vision detector more robust to
real production conditions instead of relying as heavily on a fixed camera
layout and hand-tuned thresholds. I would also test the system on real images
with different lighting, camera angles, part variations, and background
conditions.

Another improvement would be to make the threshold values configurable rather
than keeping them as constants in the detector. That would make it easier to
calibrate the system for a different camera or production line.
-

### Rough attribution (honest estimate)
- Architecture/design decisions: _50___% you / _50___% AI-suggested
- Code written __40__%vs. AI-generated-then-reviewed-by-you: __60__%
- Debugging/tuning (e.g. the detector iterations above) done by you _20___%
  vs. by Claude: _80___%

### What you personally learned
Working through this project helped me understand how a computer-vision
inspection pipeline can be separated into different responsibilities. I
learned that preprocessing is important because bad input should be handled
without crashing the entire batch. I also learned why expected visual features
can cause false positives: the normal edges of a bolt can look like a defect
to a generic edge detector. The golden-template approach showed me how
subtracting known-good structure can make anomaly detection more targeted.
-
