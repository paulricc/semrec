"""Run the judge over several systems and summarise with uncertainty and sanity controls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semrec.eval.bootstrap import bootstrap_indices, mean_ci
from semrec.judge.judges import Judge
from semrec.judge.rubric import ItemView


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa between two label sequences (e.g. judge vs human)."""
    if not a:
        return float("nan")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def kendall_tau(x: list[float], y: list[float]) -> float:
    """Kendall tau-a between two score lists (system-level rank agreement)."""
    n = len(x)
    if n < 2:
        return float("nan")
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s / (n * (n - 1) / 2))


@dataclass
class JudgeInputs:
    """Everything the judge evaluation needs, already reduced to content views."""

    users: list[int]
    histories: dict[int, list[ItemView]]
    lists: dict[str, dict[int, list[ItemView]]]  # system -> user -> recommended list
    offline_ndcg: dict[str, float] = field(default_factory=dict)  # system -> NDCG@10 for rank agreement


def _winner_value(verdict_ab: str | None, verdict_ba: str | None) -> tuple[float | None, bool]:
    """Combine both orderings into a score for system X (1 win / 0.5 tie / 0 loss) and a
    flag saying whether the two orderings agreed. Order 1 puts X as A; order 2 puts X as B."""
    if verdict_ab is None or verdict_ba is None:
        return None, False
    x1 = {"A": 1.0, "B": 0.0, "tie": 0.5}[verdict_ab]
    x2 = {"B": 1.0, "A": 0.0, "tie": 0.5}[verdict_ba]
    consistent = x1 == x2
    return (x1 + x2) / 2, consistent


def run_judge(
    judge: Judge, inp: JudgeInputs, pairs: list[tuple[str, str]], seed: int, resamples: int = 1000
) -> dict[str, Any]:
    """Pointwise scores for every system and position-debiased pairwise win rates for ``pairs``."""
    out: dict[str, Any] = {
        "judge": judge.name,
        "n_users": len(inp.users),
        "pointwise": {},
        "pairwise": {},
    }
    idx = bootstrap_indices(len(inp.users), resamples, seed)
    for sysname, per_user in inp.lists.items():
        rows: dict[str, list[float]] = {m: [] for m in ("relevance", "diversity", "overall")}
        for u in inp.users:
            pv = judge.pointwise(inp.histories[u], per_user[u])
            for m in rows:
                rows[m].append(np.nan if pv is None else float(getattr(pv, m)))
        out["pointwise"][sysname] = {
            m: {"mean": float(np.nanmean(v)), "ci": [mean_ci(np.nan_to_num(np.array(v), nan=np.nanmean(v)), idx).lo, mean_ci(np.nan_to_num(np.array(v), nan=np.nanmean(v)), idx).hi]}
            for m, v in rows.items()
        }  # fmt: skip
    for x, y in pairs:
        vals: list[float] = []
        consistent = 0
        for u in inp.users:
            h, lx, ly = inp.histories[u], inp.lists[x][u], inp.lists[y][u]
            v, ok = _winner_value(judge.pairwise(h, lx, ly), judge.pairwise(h, ly, lx))
            if v is not None:
                vals.append(v)
                consistent += ok
        arr = np.array(vals)
        ci = mean_ci(arr, bootstrap_indices(len(arr), resamples, seed)) if len(arr) else None
        out["pairwise"][f"{x}_vs_{y}"] = {
            "n": len(vals), "win_rate": ci.mean if ci else None, "ci": [ci.lo, ci.hi] if ci else None,
            "position_consistency": consistent / max(len(vals), 1), "x_wins": float((arr == 1.0).mean()) if len(arr) else None,
            "ties_or_split": float((arr == 0.5).mean()) if len(arr) else None,
        }  # fmt: skip
    systems = [s for s in inp.offline_ndcg if s in out["pointwise"]]
    if len(systems) >= 3:
        out["rank_agreement_kendall_tau"] = kendall_tau(
            [out["pointwise"][s]["overall"]["mean"] for s in systems],
            [inp.offline_ndcg[s] for s in systems],
        )
    out["parse_failures"] = judge.failures
    return out


def render_judge_markdown(res: dict[str, Any], note: str = "") -> str:
    """Markdown block for results.md."""
    L = [f"Judge: `{res['judge']}` on {res['n_users']} users; each list shows 5 items; temperature 0. {note}", "",
         "| System | Relevance | Diversity | Overall |", "|---|---|---|---|"]  # fmt: skip
    for s, v in res["pointwise"].items():
        L.append(
            f"| {s} | "
            + " | ".join(
                f"{v[m]['mean']:.2f} [{v[m]['ci'][0]:.2f}, {v[m]['ci'][1]:.2f}]"
                for m in ("relevance", "diversity", "overall")
            )
            + " |"
        )
    L += [
        "",
        "| Pair (X vs Y) | n | X win rate (ties = 0.5) | 95% CI | X wins in both orders | Position-consistent |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in res["pairwise"].items():
        if v["n"]:
            L.append(
                f"| {k.replace('_vs_', ' vs ')} | {v['n']} | {v['win_rate']:.3f} | [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] | {v['x_wins']:.3f} | {v['position_consistency']:.3f} |"
            )
    if "rank_agreement_kendall_tau" in res:
        L += [
            "",
            f"System-level rank agreement between judge overall score and offline NDCG@10 (Kendall tau): **{res['rank_agreement_kendall_tau']:.2f}**.",
        ]
    L += ["", f"Unparseable judge outputs: {res['parse_failures']}."]
    return "\n".join(L)
