"""The CI gate: thresholds a run's summary must meet, read from `eval/gate.json`."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from app.eval.report import Summary


class Gate(BaseModel):
    # A misspelt key must fail loudly, not leave a threshold unchecked.
    model_config = ConfigDict(extra="forbid")

    acl_leaks_max: int
    stale_hits_max: int
    hit_at_5_min: float
    recall_at_5_min: float


def load_gate(path: Path) -> Gate:
    try:
        return Gate.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ValueError(f"bad gate file {path.name}: {exc}") from exc


def check_gate(summary: Summary, gate: Gate) -> list[str]:
    """One line per breached threshold; empty when the run passes."""
    hit5 = summary.overall.hit.get(5, 0.0)
    recall5 = summary.overall.recall.get(5, 0.0)
    breaches: list[str] = []
    if hit5 < gate.hit_at_5_min:
        breaches.append(f"hit@5 {hit5:.2f} < {gate.hit_at_5_min:.2f}")
    if recall5 < gate.recall_at_5_min:
        breaches.append(f"recall@5 {recall5:.2f} < {gate.recall_at_5_min:.2f}")
    if summary.acl_leaks > gate.acl_leaks_max:
        breaches.append(f"acl leaks {summary.acl_leaks} > {gate.acl_leaks_max}")
    if summary.stale_hits > gate.stale_hits_max:
        breaches.append(f"stale hits {summary.stale_hits} > {gate.stale_hits_max}")
    return breaches
