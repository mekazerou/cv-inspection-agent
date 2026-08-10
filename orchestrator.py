"""
agents/orchestrator.py

Coordinates the 3-agent pipeline (Tier 3):

    PerceptionAgent --PerceptionMessage--> AnalystAgent --DecisionMessage--> ReporterAgent

Stage 1 (Input Ingestion) also lives here: accepts a single image OR a
folder of images (batch), never a single hard-coded path.

Usage:
    python agents/orchestrator.py --image data/sample/tray_000.png
    python agents/orchestrator.py --folder data/sample
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.perception_agent import PerceptionAgent
from agents.planner_agent import AnalystAgent
from agents.reporter_agent import ReporterAgent
import cv2


class Orchestrator:
    def __init__(self, results_dir="results"):
        self.perception = PerceptionAgent()
        self.analyst = AnalystAgent()
        self.reporter = ReporterAgent(results_dir=results_dir)
        self.handoff_log = []

    def run_one(self, image_path: str) -> dict:
        t0 = time.time()
        perception_out = self.perception.process(image_path)
        self.handoff_log.append({
            "from": "PerceptionAgent", "to": "AnalystAgent",
            "image": os.path.basename(image_path),
            "status": "rejected" if isinstance(perception_out, dict) else "ok",
        })

        if isinstance(perception_out, dict):
            # Preprocessing rejected the input -- fail gracefully, log it,
            # do NOT crash the batch.
            result = {
                "input_file": os.path.basename(image_path),
                "final_decision": "REJECTED",
                "reason": perception_out["reason"],
                "latency_sec": round(time.time() - t0, 4),
            }
            trace_path = os.path.join(self.reporter.traces_dir,
                                       f"{os.path.splitext(os.path.basename(image_path))[0]}_trace.json")
            with open(trace_path, "w") as f:
                json.dump(result, f, indent=2)
            return result

        decision_out = self.analyst.decide(perception_out)
        self.handoff_log.append({
            "from": "AnalystAgent", "to": "ReporterAgent",
            "image": perception_out.image_file,
            "decision": decision_out.decision,
        })

        img = cv2.imread(image_path)
        # reload + resize to the same calibrated frame preprocessing used,
        # so annotation coordinates line up with detection coordinates
        img = cv2.resize(img, (720, 560), interpolation=cv2.INTER_AREA)

        trace = self.reporter.report(img, perception_out, decision_out)
        trace["latency_sec"] = round(time.time() - t0, 4)
        return trace

    def run_batch(self, paths):
        results = []
        for p in paths:
            results.append(self.run_one(p))
        return results


def main():
    ap = argparse.ArgumentParser(description="Visual Inspection multi-agent pipeline")
    ap.add_argument("--image", type=str, help="path to a single image")
    ap.add_argument("--folder", type=str, help="path to a folder of images")
    ap.add_argument("--results", type=str, default="results")
    args = ap.parse_args()

    if not args.image and not args.folder:
        ap.error("provide --image or --folder")

    paths = [args.image] if args.image else sorted(
        glob.glob(os.path.join(args.folder, "*.png")) +
        glob.glob(os.path.join(args.folder, "*.jpg"))
    )

    orch = Orchestrator(results_dir=args.results)
    results = orch.run_batch(paths)

    n_pass = sum(1 for r in results if r.get("final_decision") == "PASS")
    n_fail = sum(1 for r in results if r.get("final_decision") == "FAIL")
    n_review = sum(1 for r in results if r.get("final_decision") == "REVIEW")
    n_rejected = sum(1 for r in results if r.get("final_decision") == "REJECTED")

    print(f"\nProcessed {len(results)} image(s):")
    print(f"  PASS: {n_pass}  FAIL: {n_fail}  REVIEW: {n_review}  REJECTED(bad input): {n_rejected}")
    print(f"  Results -> {args.results}/images/, {args.results}/traces/")

    with open(os.path.join(args.results, "handoff_log.json"), "w") as f:
        json.dump(orch.handoff_log, f, indent=2)


if __name__ == "__main__":
    main()
