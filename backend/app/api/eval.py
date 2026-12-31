"""Evaluation reports, Admin only: failure details quote restricted documents."""

import re
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.security import require_role
from app.core.users import User
from app.eval.report import RUN_ID_PATTERN, RunReport, RunSummary

router = APIRouter(prefix="/eval", tags=["eval"])

Admin = Annotated[User, Depends(require_role("admin"))]
_RUN_ID = re.compile(RUN_ID_PATTERN)


def _report_paths(reports_dir: Path) -> list[Path]:
    if not reports_dir.is_dir():
        return []
    return sorted(
        (p for p in reports_dir.glob("*.json") if _RUN_ID.match(p.stem)),
        key=lambda p: p.stem,
        reverse=True,
    )


@router.get("/runs")
def list_runs(_: Admin, settings: Annotated[Settings, Depends(get_settings)]) -> list[RunSummary]:
    summaries: list[RunSummary] = []
    for path in _report_paths(settings.eval_reports_dir):
        try:
            report = RunReport.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            continue  # a half-written or hand-edited file must not break the list
        summaries.append(RunSummary.of(report))
    return summaries


@router.get("/runs/{run_id}")
def get_run(
    run_id: str, _: Admin, settings: Annotated[Settings, Depends(get_settings)]
) -> RunReport:
    not_found = HTTPException(status.HTTP_404_NOT_FOUND, detail="Run not found")
    # Validate before building any path, then confirm the path stays inside the directory.
    if not _RUN_ID.match(run_id):
        raise not_found
    base = settings.eval_reports_dir.resolve()
    path = (base / f"{run_id}.json").resolve()
    if path.parent != base or not path.is_file():
        raise not_found
    return RunReport.model_validate_json(path.read_text(encoding="utf-8"))
