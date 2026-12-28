"""A replayable, ordered set of user-authored candidates."""
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from .planner import ExperimentPlan


class Component(BaseModel):
    """Trusted local Python. The text is saved with the run, so resume and replay
    need no other file. Only the user's own queue carries one, never a planner."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=130)
    source: str = Field(min_length=1, max_length=200_000)


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan: ExperimentPlan
    component: Component | None = None
    source: str = Field(default="", max_length=300)
    tags: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=4000)


class ManualPlanner(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: ClassVar[str] = "manual"
    candidates: list[Candidate] = Field(min_length=1, max_length=200)
    workers: int = Field(default=1, ge=1, le=2)
    score_target: float | None = None
    latency_ms: float | None = Field(default=None, gt=0)
    size_mb: float | None = Field(default=None, gt=0)

    def meets(self, record):
        return ((self.latency_ms is None or record["predict_ms_per_1k_rows"] <= self.latency_ms)
                and (self.size_mb is None or (record.get("fold_bytes") or float("inf")) <= self.size_mb * 1_000_000))

    def summary(self, scored):
        if self.latency_ms is None and self.size_mb is None:
            return ""
        goals = []
        if self.latency_ms is not None:
            goals.append(f"{self.latency_ms:g} ms per 1,000 rows")
        if self.size_mb is not None:
            goals.append(f"{self.size_mb:g} MB")
        limits = " and ".join(goals)
        if any(self.meets(e) for e in scored):
            return f"Best validation score within first-fold estimates of {limits}."
        return f"No candidate met the first-fold goals of {limits}. Selected the best validation score instead."
