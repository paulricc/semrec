"""End-to-end smoke: pipeline -> report -> regression gates -> API call on the packaged model (§9.5)."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from semrec.serve.app import create_app
from semrec.serve.recommender import PackagedRecommender

pytestmark = pytest.mark.e2e
REF = json.loads((Path(__file__).parent / "reference_smoke.json").read_text())
MARGIN = 0.05  # configured minimum NDCG@10 margin over Popularity


def test_regression_gates(smoke_run) -> None:  # type: ignore[no-untyped-def]
    _, res = smoke_run
    m = res["models"]
    pop = m["popularity"]["seed_mean"]["ndcg@10"]
    assert m["gen_rqvae"]["seed_mean"]["ndcg@10"] > pop + MARGIN, "main model must beat Popularity"
    assert m["sasrec"]["seed_mean"]["ndcg@10"] > pop + MARGIN, "SASRec must beat Popularity"
    assert m["gen_rqvae"]["meta"]["invalid_rate_constrained"] == 0.0


def test_metrics_within_tolerance_of_reference(smoke_run) -> None:  # type: ignore[no-untyped-def]
    _, res = smoke_run
    for model, ref in REF["ndcg@10"].items():
        got = res["models"][model]["seed_mean"]["ndcg@10"]
        assert abs(got - ref) <= REF["tolerance"], f"{model}: {got:.4f} vs reference {ref:.4f}"


def test_api_against_packaged_model(smoke_run) -> None:  # type: ignore[no-untyped-def]
    p, _ = smoke_run
    pkg = p.runs["package"].path
    rec = PackagedRecommender(pkg, device="cpu")
    with TestClient(create_app(rec)) as c:
        assert c.get("/readyz").status_code == 200
        items = rec.items
        hist = [int(x) for x in items["raw_item_id"].to_list()[:5]]
        body = c.post("/v1/recommend", json={"history": hist, "k": 5}).json()
        assert not body["fallback_used"] and len(body["items"]) == 5
        assert not {i["item_id"] for i in body["items"]} & set(hist)
        assert all(len(i["sid"]) == 4 for i in body["items"])
        uid = next(iter(rec.users))
        assert c.post("/v1/recommend", json={"user_id": uid, "k": 3}).status_code == 200
        assert c.get(f"/v1/items/{hist[0]}").json()["title"]
        assert np.isfinite([i["score"] for i in body["items"]]).all()
