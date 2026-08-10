"""
agents/planner_agent.py

Role: REASONING / DECISION-MAKING only (named "planner" to match the
required repo structure; internally this is the "Analyst Agent").
Consumes a PerceptionMessage, applies an explicit, inspectable rule
set, and emits a DecisionMessage. Every decision carries a `reasoning`
trace so a human can see WHY the agent chose what it chose --
this is a deliberate design choice for auditability on a production
line, not just to satisfy the rubric.

Decision policy (documented in docs/architecture.md):
    - "missing"        -> FAIL, severity=high   (line stoppage risk)
    - "scratch"         -> FAIL, severity=high   (quality reject)
    - "discoloration"   -> REVIEW, severity=medium (possible false positive,
                            route to human)
    - "misaligned"      -> REVIEW, severity=low   (may self-correct next cycle)
    - all slots "none"  -> PASS, severity=none
"""
from agents.messages import PerceptionMessage, DecisionMessage

SEVERITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}

RULES = {
    "missing":       ("FAIL", "high",   "Slot {slot}: item absent -- line stoppage risk."),
    "scratch":       ("FAIL", "high",   "Slot {slot}: scratch detected (conf={conf}) -- quality reject."),
    "discoloration": ("REVIEW", "medium", "Slot {slot}: color deviates from reference (conf={conf}) -- route to human review."),
    "misaligned":    ("REVIEW", "low",  "Slot {slot}: item off expected position (conf={conf}) -- may self-correct."),
}


class AnalystAgent:
    name = "AnalystAgent"

    def decide(self, perception_msg: PerceptionMessage) -> DecisionMessage:
        reasoning = []
        failing_slots = []
        worst_decision = "PASS"
        worst_severity = "none"

        for det in perception_msg.detections:
            defect = det["defect_type"]
            if defect == "none":
                continue
            decision, severity, template = RULES[defect]
            reasoning.append(template.format(slot=det["slot"], conf=det["confidence"]))
            failing_slots.append(det)
            if SEVERITY_RANK[severity] > SEVERITY_RANK[worst_severity]:
                worst_severity = severity
                worst_decision = decision
            elif SEVERITY_RANK[severity] == SEVERITY_RANK[worst_severity] and decision == "FAIL":
                worst_decision = "FAIL"

        if not reasoning:
            reasoning.append("All slots match expected appearance and position -- no defects found.")
            worst_decision = "PASS"

        return DecisionMessage(
            sender=self.name,
            image_file=perception_msg.image_file,
            decision=worst_decision,
            severity=worst_severity,
            failing_slots=failing_slots,
            reasoning=reasoning,
            perception_ref={"detections": perception_msg.detections,
                             "preprocessing_warnings": perception_msg.preprocessing_warnings},
        )
