from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, get_settings
from app.eval.report import (
    MetricSet,
    RunConfig,
    RunInputs,
    RunReport,
    Summary,
)
from app.main import create_app

NEWER, OLDER = "20261231T120000Z", "20261230T090000Z"


def _report(run_id: str, hit5: float = 0.5) -> RunReport:
    overall = MetricSet(
        n=1, hit={5: hit5}, precision={5: 0.2}, recall={5: hit5}, ndcg={5: 0.4}, mrr=0.5
    )
    return RunReport(
        run_id=run_id,
        created_at="2026-12-31T12:00:00+00:00",
        config=RunConfig(
            embed_model="bge-m3",
            chat_model=None,
            prefetch_limit=20,
            k_values=[3, 5, 10],
            collection="ekoa_chunks_eval",
        ),
        inputs=RunInputs(golden_sha256="0" * 64, corpus_sha256={}),
        summary=Summary(overall=overall, by_category={}, acl_leaks=0, stale_hits=0, answers=None),
        items=[],
    )


def _app(reports_dir: Path) -> FastAPI:
    app = create_app()
    settings = get_settings().model_copy(update={"eval_reports_dir": reports_dir})
    app.dependency_overrides[get_settings] = lambda: settings
    return app


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    for run_id, hit5 in ((OLDER, 0.25), (NEWER, 0.75)):
        (tmp_path / f"{run_id}.json").write_text(
            _report(run_id, hit5).model_dump_json(), encoding="utf-8"
        )
    (tmp_path / "notes.txt").write_text("not a report", encoding="utf-8")
    return tmp_path


def _auth(client: TestClient, username: str) -> dict[str, str]:
    token = client.post("/api/auth/login", json={"username": username}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("username", ["employee", "support_agent", "finance_manager"])
def test_eval_requires_admin(reports: Path, username: str) -> None:
    client = TestClient(_app(reports))
    headers = _auth(client, username)

    assert client.get("/api/eval/runs", headers=headers).status_code == 403
    assert client.get(f"/api/eval/runs/{NEWER}", headers=headers).status_code == 403


def test_eval_requires_token(reports: Path) -> None:
    client = TestClient(_app(reports))

    assert client.get("/api/eval/runs").status_code == 401
    assert client.get(f"/api/eval/runs/{NEWER}").status_code == 401


def test_list_newest_first(reports: Path) -> None:
    client = TestClient(_app(reports))

    body = client.get("/api/eval/runs", headers=_auth(client, "admin")).json()

    assert [r["run_id"] for r in body] == [NEWER, OLDER]  # notes.txt ignored
    assert body[0]["hit_at_5"] == 0.75
    assert body[0]["has_answers"] is False


def test_list_empty_dir(tmp_path: Path) -> None:
    client = TestClient(_app(tmp_path / "missing"))

    assert client.get("/api/eval/runs", headers=_auth(client, "admin")).json() == []


def test_get_run(reports: Path) -> None:
    client = TestClient(_app(reports))

    response = client.get(f"/api/eval/runs/{NEWER}", headers=_auth(client, "admin"))

    assert response.status_code == 200
    report = RunReport.model_validate(response.json())
    assert report.run_id == NEWER
    assert report.summary.overall.hit[5] == 0.75


def test_bad_run_id_404(reports: Path) -> None:
    client = TestClient(_app(reports))
    admin = _auth(client, "admin")

    for bad in ["..%2F..%2Fetc%2Fpasswd", f"{NEWER}.json", "latest", "20261231T120000", "notes"]:
        response = client.get(f"/api/eval/runs/{bad}", headers=admin)
        assert response.status_code == 404, bad


def test_missing_run_404(reports: Path) -> None:
    client = TestClient(_app(reports))

    response = client.get("/api/eval/runs/20200101T000000Z", headers=_auth(client, "admin"))

    assert response.status_code == 404
    assert response.json() == {"detail": "Run not found"}


def test_list_skips_corrupt_report(reports: Path) -> None:
    (reports / "20270101T000000Z.json").write_text("{half written", encoding="utf-8")
    client = TestClient(_app(reports))

    body = client.get("/api/eval/runs", headers=_auth(client, "admin")).json()

    assert [r["run_id"] for r in body] == [NEWER, OLDER]


BASELINE = REPO_ROOT / "eval" / "reports" / "20261231T191517Z.json"


def test_committed_baseline_still_loads(tmp_path: Path) -> None:
    report = RunReport.model_validate_json(BASELINE.read_text(encoding="utf-8"))
    assert report.config.retrieval == "rrf"
    assert report.config.reranker_model is None
    assert report.summary.latency is None

    (tmp_path / BASELINE.name).write_bytes(BASELINE.read_bytes())
    client = TestClient(_app(tmp_path))
    runs = client.get("/api/eval/runs", headers=_auth(client, "admin")).json()
    assert [r["run_id"] for r in runs] == ["20261231T191517Z"]
    assert runs[0]["retrieval"] == "rrf"
