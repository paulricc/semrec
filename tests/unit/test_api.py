import time

import pytest
from fastapi.testclient import TestClient

from semrec.config.schema import ServeConfig
from semrec.serve.app import create_app
from semrec.serve.fallback import PopularityFallback
from semrec.serve.schemas import ItemResponse

ITEMS = {100: "Alpha", 101: "Beta", 102: "Gamma", 103: "Delta"}


class FakeRec:
    model_version = "fake-1"

    def __init__(self, slow: float = 0.0, fail: bool = False) -> None:
        self.slow, self.fail = slow, fail

    def warmup(self) -> None:
        return None

    def known_item(self, raw_id: int) -> bool:
        return raw_id in ITEMS

    def known_user_history(self, user_id: str) -> list[int] | None:
        return [100, 101] if user_id == "u1" else None

    def recommend(self, history_raw, k, exclude_seen):  # type: ignore[no-untyped-def]
        time.sleep(self.slow)
        if self.fail:
            raise RuntimeError("boom")
        return [(i, t, -1.0, [1, 2, 3, 0]) for i, t in ITEMS.items() if i not in history_raw][:k]

    def popular(self, k, exclude_raw):  # type: ignore[no-untyped-def]
        return [(i, t, 0.1, [0, 0, 0, 0]) for i, t in ITEMS.items() if i not in exclude_raw][:k]

    def item(self, raw_id: int) -> ItemResponse | None:
        return (
            ItemResponse(item_id=raw_id, title=ITEMS[raw_id], year=2000, genres=["x"], sid=[1, 2, 3, 0])
            if raw_id in ITEMS
            else None
        )

    def search(self, query, limit):  # type: ignore[no-untyped-def]
        return [(i, t) for i, t in ITEMS.items() if query.lower() in t.lower()][:limit]


def client(rec: FakeRec | None = None, **cfg: object) -> TestClient:
    return TestClient(create_app(rec or FakeRec(), ServeConfig(**cfg)))  # type: ignore[arg-type]


def test_health_ready_and_metrics() -> None:
    with client() as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 200
        assert b"semrec_requests_total" in c.get("/metrics").content


def test_not_ready_without_model() -> None:
    with TestClient(create_app(None, ServeConfig(model_dir=""))) as c:
        assert c.get("/readyz").status_code == 503
        assert c.post("/v1/recommend", json={"history": [100]}).status_code == 503


def test_recommend_by_history_schema_and_exclusion() -> None:
    with client() as c:
        r = c.post("/v1/recommend", json={"history": [100, 101], "k": 2})
        body = r.json()
        assert r.status_code == 200 and not body["fallback_used"] and body["model_version"] == "fake-1"
        assert [i["item_id"] for i in body["items"]] == [102, 103]
        assert set(body["items"][0]) == {"item_id", "title", "score", "sid"} and "x-request-id" in r.headers


def test_recommend_by_user_and_unknown_user_falls_back() -> None:
    with client() as c:
        assert c.post("/v1/recommend", json={"user_id": "u1"}).json()["fallback_used"] is False
        r = c.post("/v1/recommend", json={"user_id": "nobody"}).json()
        assert r["fallback_used"] is True and len(r["items"]) > 0


def test_unknown_items_dropped_then_fallback() -> None:
    with client() as c:
        mixed = c.post("/v1/recommend", json={"history": [100, 999]}).json()
        assert mixed["fallback_used"] is False
        only_unknown = c.post("/v1/recommend", json={"history": [999]}).json()
        assert only_unknown["fallback_used"] is True
        assert c.post("/v1/recommend", json={"history": []}).json()["fallback_used"] is True


def test_timeout_and_error_fall_back() -> None:
    with client(FakeRec(slow=0.5), timeout_s=0.05) as c:
        assert c.post("/v1/recommend", json={"history": [100]}).json()["fallback_used"] is True
    with client(FakeRec(fail=True)) as c:
        r = c.post("/v1/recommend", json={"history": [100]})
        assert r.status_code == 200 and r.json()["fallback_used"] is True
        assert b'semrec_errors_total{type="generation"} 1.0' in c.get("/metrics").content


def test_fallback_disabled_returns_503() -> None:
    with client(FakeRec(fail=True), fallback_enabled=False) as c:
        assert c.post("/v1/recommend", json={"history": [100]}).status_code == 503


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"user_id": "u", "history": [1]},
        {"history": [1], "k": 0},
        {"history": [1], "k": 101},
        {"history": list(range(201))},
        {"history": ["a"]},
        {"history": [1], "extra": 1},
    ],
)
def test_validation_rejects(payload: dict) -> None:
    with client() as c:
        assert c.post("/v1/recommend", json=payload).status_code == 422


def test_items_and_search() -> None:
    with client() as c:
        assert c.get("/v1/items/100").json()["title"] == "Alpha"
        assert c.get("/v1/items/5").status_code == 404
        assert c.get("/v1/search", params={"q": "alp"}).json() == [{"item_id": 100, "title": "Alpha"}]


def test_popularity_fallback_excludes_seen() -> None:
    f = PopularityFallback([5, 9, 1])
    assert [i for i, _ in f.top(2, {1})] == [0, 2]
