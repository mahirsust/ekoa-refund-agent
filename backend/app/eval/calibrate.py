"""Judge calibration: how often the judge's faithfulness verdict matches a person's.

CLI (from the repo root):
  uv run python -m app.eval.calibrate export RUN_ID [--force]
      Write eval/datasets/judge-labels.jsonl from a judged run: one line per answered item
      with its question, sources and answer, and `"faithful": null` for you to fill in.
  uv run python -m app.eval.calibrate score
      Run the judge's faithfulness check on the labelled answers and write
      eval/calibration/<timestamp>.json. Judged runs then report it.

The judge calls an answer faithful when every statement is supported (faithfulness 1.0).
"""

import argparse
import hashlib
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.core.config import REPO_ROOT
from app.eval.judge import faithfulness_score, judge_faithfulness, source_text
from app.eval.report import RUN_ID_FORMAT, RUN_ID_PATTERN, CalibrationSummary, RunReport
from app.llm.base import ChatModel

LABELS_PATH = REPO_ROOT / "eval" / "datasets" / "judge-labels.jsonl"
CALIBRATION_DIR = REPO_ROOT / "eval" / "calibration"
ANSWER_K = 5  # sources the answer step was given


class LabelItem(BaseModel):
    id: str
    question: str
    sources: list[str]
    answer: str
    faithful: bool | None  # filled in by a person: true, false, or null to skip


def read_labels(path: Path) -> list[LabelItem]:
    rows: list[LabelItem] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(LabelItem.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
    return rows


def export_labels(report: RunReport, path: Path, *, force: bool = False) -> int:
    """Write one unlabelled row per answered answerable item. Refuses to replace a file that
    already holds labels unless `force`."""
    if path.exists() and not force and any(r.faithful is not None for r in read_labels(path)):
        raise FileExistsError(f"{path.name} already has labels; use --force to replace it")
    rows = [
        LabelItem(
            id=item.id,
            question=item.question,
            sources=[
                source_text(r.doc_id, r.version, r.clause_id, r.text)
                for r in item.retrieved[:ANSWER_K]
            ],
            answer=item.answer.text,
            faithful=None,
        )
        for item in report.items
        if item.answerable
        and item.answer is not None
        and not item.answer.declined
        and item.answer.text is not None
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 text, not \u escapes, so the file stays readable while labelling.
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")
    return len(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_labels(
    judge: ChatModel, judge_model: str, path: Path, now: datetime | None = None
) -> CalibrationSummary:
    labelled = [r for r in read_labels(path) if r.faithful is not None]
    if not labelled:
        raise ValueError(f"no labelled items in {path.name}: set faithful to true or false")
    agree = yes_no = no_yes = missing = 0
    for row in labelled:
        statements = judge_faithfulness(judge, row.answer, row.sources)
        if statements is None:
            missing += 1
            continue
        judge_says = faithfulness_score(statements) == 1.0
        if judge_says == row.faithful:
            agree += 1
        elif judge_says:
            yes_no += 1
        else:
            no_yes += 1
    scored = len(labelled) - missing
    return CalibrationSummary(
        created_at=(now or datetime.now(UTC)).astimezone(UTC).isoformat(),
        judge_model=judge_model,
        labels_sha256=_sha256(path),
        n=len(labelled),
        agreement=agree / scored if scored else 0.0,
        judge_yes_human_no=yes_no,
        judge_no_human_yes=no_yes,
        judge_missing=missing,
    )


def write_calibration(summary: CalibrationSummary, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(summary.created_at).astimezone(UTC).strftime(RUN_ID_FORMAT)
    path = directory / f"{stamp}.json"
    path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def latest_calibration(
    directory: Path, judge_model: str, labels_path: Path
) -> CalibrationSummary | None:
    """The newest calibration for this judge and the labels file as it is now."""
    if not directory.is_dir() or not labels_path.is_file():
        return None
    sha = _sha256(labels_path)
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            cal = CalibrationSummary.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            continue
        if cal.judge_model == judge_model and cal.labels_sha256 == sha:
            return cal
    return None


def main(argv: list[str]) -> int:
    from app.core import config as app_config
    from app.llm.factory import get_judge

    parser = argparse.ArgumentParser(prog="python -m app.eval.calibrate")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write answers from a judged run for labelling")
    export.add_argument("run_id")
    export.add_argument("--force", action="store_true", help="replace a file that has labels")
    commands.add_parser("score", help="score the judge against the labels")
    args = parser.parse_args(argv)
    settings = app_config.get_settings()

    if args.command == "export":
        if not re.match(RUN_ID_PATTERN, args.run_id):
            parser.error("RUN_ID looks like 20270101T120000Z")
        report_path = settings.eval_reports_dir / f"{args.run_id}.json"
        try:
            report = RunReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            count = export_labels(report, LABELS_PATH, force=args.force)
        except (OSError, ValueError) as exc:  # FileExistsError is an OSError
            print(exc, file=sys.stderr)
            return 1
        print(f"Wrote {count} answers to {LABELS_PATH}")
        print('Set "faithful" to true or false on each line (leave null to skip), then run score.')
        return 0

    try:
        summary = score_labels(get_judge(settings), settings.judge_model, LABELS_PATH)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    path = write_calibration(summary, CALIBRATION_DIR)
    print(f"Wrote {path}")
    print(
        f"{summary.judge_model} agrees with your labels on {summary.agreement:.0%} of "
        f"{summary.n - summary.judge_missing} answers ({summary.judge_missing} not scored). "
        f"Judge said faithful, you said not: {summary.judge_yes_human_no}. "
        f"Judge said not, you said faithful: {summary.judge_no_human_yes}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
