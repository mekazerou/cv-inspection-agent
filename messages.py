"""
agents/messages.py

Defined message formats passed between agents (Tier 3 requirement).
Every hand-off in the pipeline uses one of these two message types, and
the Orchestrator logs every message it routes to results/traces/.

    PerceptionMessage : PerceptionAgent -> AnalystAgent
    DecisionMessage   : AnalystAgent    -> ReporterAgent
"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any


@dataclass
class PerceptionMessage:
    """What the Perception Agent hands to the Analyst Agent."""
    sender: str
    image_file: str
    preprocessing_warnings: List[str]
    detections: List[Dict[str, Any]]   # list of Detection.to_dict()

    def to_dict(self):
        return asdict(self)


@dataclass
class DecisionMessage:
    """What the Analyst Agent hands to the Reporter Agent."""
    sender: str
    image_file: str
    decision: str                 # "PASS" | "FAIL" | "REVIEW"
    severity: str                 # "none" | "low" | "medium" | "high"
    failing_slots: List[Dict[str, Any]]
    reasoning: List[str]          # human-readable rule trace: WHY this decision
    perception_ref: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
