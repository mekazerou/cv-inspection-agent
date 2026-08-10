"""
agents/perception_agent.py

Role: PERCEPTION only. Takes a validated image, runs the CV detector,
and emits a PerceptionMessage. Does not make pass/fail decisions --
that is the Analyst Agent's job. This separation is what makes it a
true multi-agent system rather than one script with functions.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import detector, preprocess
from agents.messages import PerceptionMessage


class PerceptionAgent:
    name = "PerceptionAgent"

    def process(self, image_path: str) -> "PerceptionMessage | dict":
        """
        Stage 2 (preprocess) + Stage 3 (perception) live here.
        Returns a PerceptionMessage on success, or a dict describing a
        rejected input on failure (so the orchestrator can log it and
        move on instead of crashing).
        """
        pre = preprocess.preprocess(image_path)
        fname = os.path.basename(image_path)

        if not pre.ok:
            return {
                "sender": self.name,
                "image_file": fname,
                "status": "rejected",
                "reason": pre.reason,
            }

        detections = detector.detect(pre.image)
        msg = PerceptionMessage(
            sender=self.name,
            image_file=fname,
            preprocessing_warnings=pre.warnings,
            detections=[d.to_dict() for d in detections],
        )
        return msg
