"""Model packaging: everything the serving layer needs in one directory.

``artifacts/model/<hash>/`` holds weights, the extended tokenizer, ``sid_map.parquet``, the
trie, the resolved config and ``model_card.md``. Serving loads *only* this directory.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from semrec.config.schema import Config
from semrec.models.generative.datasets import ItemCatalog
from semrec.models.generative.decode import build_trie
from semrec.models.generative.tokenizer_ext import make_vocab


def package_model(
    cfg: Config, gen_dir: Path, sid_dir: Path, embed_dir: Path, data_dir: Path, out: Path
) -> dict[str, object]:
    """Copy weights + sidecar files into ``out`` and write a model card stub."""
    shutil.copytree(gen_dir / "hf", out / "hf")
    shutil.copy(sid_dir / "sid_map.parquet", out / "sid_map.parquet")
    shutil.copy(sid_dir / "sid_codes.npy", out / "sid_codes.npy")
    shutil.copy(embed_dir / "item_texts.json", out / "item_texts.json")
    items = pl.read_parquet(data_dir / "items.parquet")
    raw = pl.read_parquet(data_dir / "id_maps" / "items.parquet")
    items.join(raw, left_on="item_id", right_on="item_idx", suffix="_raw").select(
        pl.col("item_id"), pl.col("item_id_raw").alias("raw_item_id"), "title", "year", "genres"
    ).write_parquet(out / "items.parquet")
    split = cfg.eval.split
    train = pl.read_parquet(data_dir / f"{split}_train.parquet")
    pop = np.bincount(train["item_id"].to_numpy(), minlength=items.height)
    (out / "popularity.json").write_text(json.dumps(pop.tolist()))
    users = pl.read_parquet(data_dir / "id_maps" / "users.parquet")
    test = pl.read_parquet(data_dir / f"{split}_test.parquet").join(
        users, left_on="user_id", right_on="user_idx", suffix="_raw"
    )
    test.select(pl.col("user_id_raw").alias("raw_user_id"), "history").write_parquet(out / "user_histories.parquet")
    codes = np.load(sid_dir / "sid_codes.npy")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(out / "hf")
    vocab = make_vocab(tok, codes.shape[1] - 1, cfg.sid.codebook_size, int(codes[:, -1].max()))
    catalog = ItemCatalog(codes, [], [], [])
    trie = build_trie(catalog, vocab, tok)
    (out / "trie.json").write_text(json.dumps(trie.sequences()))
    meta = {
        "levels": codes.shape[1] - 1, "codebook_size": cfg.sid.codebook_size, "max_dedup": int(codes[:, -1].max()),
        "max_prompt_items": cfg.llm.max_prompt_items, "with_titles": cfg.llm.include_titles_in_history,
        "extra_beams": cfg.llm.extra_beams, "max_history": cfg.data.max_history, "sid_method": cfg.sid.method,
        "loss_on_history": cfg.llm.loss_on_history,
        "profile": cfg.profile, "base_model": "tiny-random" if cfg.llm.tiny else cfg.llm.base_model,
        "split": split,
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "config.json").write_text(json.dumps(cfg.model_dump(), indent=2))
    (out / "model_card.md").write_text(_model_card_stub(cfg, meta))
    return meta


def _model_card_stub(cfg: Config, meta: dict[str, object]) -> str:
    return f"""# Model card (packaged artifact)

- Base model: `{meta["base_model"]}` (license: see upstream model card)
- Semantic IDs: `{meta["sid_method"]}`, {meta["levels"]} levels x {meta["codebook_size"]} codes + dedup level
- Profile: `{cfg.profile}`; dataset: `{cfg.data.name}`
- Intended use: offline research and demonstration of generative retrieval. Offline metrics are a
  proxy; online behaviour was not tested. See `docs/model_card.md` for metrics, slices and limitations.
"""
