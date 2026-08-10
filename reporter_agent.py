"""
agents/reporter_agent.py

Role: ACTION / OUTPUT only. Consumes a DecisionMessage (+ the original
image), and produces the agent's real-world output:
  - an annotated image saved to results/images/
  - a per-run JSON trace saved to results/traces/
No decision logic lives here -- only rendering and writing.
"""
import json
import os

import cv2


class ReporterAgent:
    name = "ReporterAgent"

    def __init__(self, results_dir="results"):
        self.images_dir = os.path.join(results_dir, "images")
        self.traces_dir = os.path.join(results_dir, "traces")
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.traces_dir, exist_ok=True)

    def _annotate(self, image, decision_msg):
        out = image.copy()
        detections = decision_msg.perception_ref.get("detections", [])
        color_map = {
            "none": (0, 180, 0),
            "missing": (0, 0, 255),
            "scratch": (0, 0, 255),
            "discoloration": (0, 165, 255),
            "misaligned": (0, 200, 255),
        }
        for det in detections:
            defect = det["defect_type"]
            cx, cy = det["center"]
            color = color_map.get(defect, (255, 255, 255))
            if det["bbox"]:
                x, y, w, h = det["bbox"]
                cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            else:
                cv2.circle(out, (cx, cy), 45, color, 3)
            label = defect if defect != "none" else "ok"
            cv2.putText(out, label, (cx - 30, cy + 65), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 2, cv2.LINE_AA)

        banner_color = (0, 0, 255) if decision_msg.decision == "FAIL" else (
            (0, 165, 255) if decision_msg.decision == "REVIEW" else (0, 180, 0))
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), banner_color, -1)
        cv2.putText(out, f"{decision_msg.decision} (severity={decision_msg.severity})",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def report(self, image, perception_msg, decision_msg) -> dict:
        """
        Stage 5 (Action/Output) + Stage 6 (Logging/Traceability).
        Returns the full trace dict that was written to disk.
        """
        stem = os.path.splitext(decision_msg.image_file)[0]

        annotated = self._annotate(image, decision_msg)
        out_img_path = os.path.join(self.images_dir, f"{stem}_annotated.png")
        cv2.imwrite(out_img_path, annotated)

        trace = {
            "input_file": decision_msg.image_file,
            "pipeline": [
                {"stage": "perception", "agent": perception_msg.sender,
                 "message": perception_msg.to_dict()},
                {"stage": "reasoning", "agent": decision_msg.sender,
                 "message": decision_msg.to_dict()},
                {"stage": "action", "agent": self.name,
                 "output_image": out_img_path},
            ],
            "final_decision": decision_msg.decision,
            "severity": decision_msg.severity,
        }
        trace_path = os.path.join(self.traces_dir, f"{stem}_trace.json")
        with open(trace_path, "w") as f:
            json.dump(trace, f, indent=2)

        return trace
