"""Gradio demo: pick movies, get recommendations, see which items share SID prefixes.

The demo is a thin client over the HTTP API; it never loads the model.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


def build_demo(api_url: str | None = None) -> Any:
    """Construct the Gradio Blocks app (import is lazy; ``demo`` extra required)."""
    import gradio as gr

    base = (api_url or os.environ.get("SEMREC_API_URL", "http://localhost:8000")).rstrip("/")
    picks: dict[int, str] = {}

    def search(q: str) -> list[list[Any]]:
        if not q.strip():
            return []
        r = httpx.get(f"{base}/v1/search", params={"q": q, "limit": 15}, timeout=10)
        return [[h["item_id"], h["title"]] for h in r.json()]

    def add(evt: gr.SelectData, table: list[list[Any]]) -> str:  # type: ignore[name-defined]
        row = evt.index[0]
        iid, title = int(table.iloc[row, 0]), str(table.iloc[row, 1])
        picks[iid] = title
        return "\n".join(f"{t} ({i})" for i, t in picks.items())

    def clear() -> str:
        picks.clear()
        return ""

    def recommend(k: int) -> tuple[list[list[Any]], str]:
        if not picks:
            return [], "Pick at least one movie first."
        r = httpx.post(f"{base}/v1/recommend", json={"history": list(picks), "k": int(k)}, timeout=60)
        body = r.json()
        rows = [[it["title"], round(it["score"], 3), " ".join(f"{c}" for c in it["sid"])] for it in body["items"]]
        pick_sids = {i: httpx.get(f"{base}/v1/items/{i}", timeout=10).json()["sid"] for i in picks}
        why = []
        for it in body["items"][:5]:
            shared = [picks[i] for i, s in pick_sids.items() if s[:1] == it["sid"][:1]]
            deep = [picks[i] for i, s in pick_sids.items() if s[:2] == it["sid"][:2]]
            if deep:
                why.append(f"**{it['title']}** shares a 2-level SID prefix with: {', '.join(deep)}")
            elif shared:
                why.append(f"**{it['title']}** shares the first SID code with: {', '.join(shared)}")
            else:
                why.append(f"**{it['title']}** shares no SID prefix with your picks (learned from sequences)")
        flag = " (popularity fallback used)" if body["fallback_used"] else ""
        return (
            rows,
            f"model `{body['model_version']}`, {body['latency_ms']:.0f} ms{flag}\n\n" + "\n\n".join(why),
        )

    with gr.Blocks(title="semrec demo") as demo:
        gr.Markdown(
            "# semrec: generative recommendations with Semantic IDs\nSearch, click a row to add it to your history, then recommend."
        )
        with gr.Row():
            with gr.Column():
                q = gr.Textbox(label="Search titles")
                results = gr.Dataframe(headers=["item_id", "title"], interactive=False)
                chosen = gr.Textbox(label="Your history", lines=6, interactive=False)
                clear_btn = gr.Button("Clear")
            with gr.Column():
                k = gr.Slider(1, 30, value=10, step=1, label="k")
                go = gr.Button("Recommend", variant="primary")
                out = gr.Dataframe(headers=["title", "score (log-prob)", "semantic id"], interactive=False)
                why = gr.Markdown(label="Why these?")
        q.change(search, q, results)
        results.select(add, results, chosen)
        clear_btn.click(clear, None, chosen)
        go.click(recommend, k, [out, why])
    return demo
