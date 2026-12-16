"""MovieLens adapter. Ships only a downloader + checksum, never the data (GroupLens terms)."""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import polars as pl

from semrec.config.schema import DataConfig
from semrec.utils.logging import get_logger

log = get_logger(__name__)
_YEAR = re.compile(r"\((\d{4})\)\s*$")


def sha256_file(path: Path) -> str:
    """Streaming SHA256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_title_year(raw: str) -> tuple[str, int | None]:
    """Split ``"Toy Story (1995)"`` into (title, year); year is None when absent."""
    m = _YEAR.search(raw)
    if not m:
        return raw.strip(), None
    return raw[: m.start()].strip(), int(m.group(1))


def top_tags(tags: list[str], n: int) -> list[str]:
    """Lowercase, deduplicate and keep the top-``n`` tags by frequency (ties alphabetical)."""
    counts = Counter(t.strip().lower() for t in tags if t and t.strip())
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [t for t, _ in ranked[:n]]


class MovieLensAdapter:
    """Reads ``ml-*`` CSVs from a zip archive in ``raw_dir``."""

    def __init__(self, cfg: DataConfig, raw_dir: Path) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self.raw_dir = raw_dir
        self.zip_path = raw_dir / f"{cfg.name}.zip"

    def download(self, dest: Path) -> None:
        """Download the archive if missing and verify its checksum (when configured)."""
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"{self.name}.zip"
        if not target.exists():
            log.info("download_start", url=self.cfg.url)
            urllib.request.urlretrieve(self.cfg.url, target)  # noqa: S310 - https URL from config
        digest = sha256_file(target)
        if self.cfg.sha256 and digest != self.cfg.sha256:
            raise ValueError(f"checksum mismatch for {target}: {digest} != {self.cfg.sha256}")
        log.info("download_verified", sha256=digest)

    def _read(self, member: str, **kwargs: object) -> pl.DataFrame:
        """Extract ``member`` once next to the zip, then read it from disk (low peak memory)."""
        if not self.zip_path.exists():
            self.download(self.raw_dir)
        out_dir = self.raw_dir / f"{self.name}_extracted"
        out_dir.mkdir(exist_ok=True)
        target = out_dir / member
        if not target.exists():
            with zipfile.ZipFile(self.zip_path) as z:
                names = {Path(n).name: n for n in z.namelist()}
                with z.open(names[member]) as src, target.open("wb") as dst:
                    while chunk := src.read(1 << 22):
                        dst.write(chunk)
        return pl.read_csv(target, **kwargs)  # type: ignore[arg-type]

    def load_interactions(self) -> pl.DataFrame:
        """ratings.csv -> canonical interactions (every rating is an implicit interaction)."""
        df = self._read("ratings.csv", schema_overrides={"userId": pl.Int64, "movieId": pl.Int64})
        return df.select(
            pl.col("userId").alias("user_id"),
            pl.col("movieId").alias("item_id"),
            pl.col("timestamp").cast(pl.Int64),
            pl.col("rating").cast(pl.Float64),
        )

    def load_items(self) -> pl.DataFrame:
        """movies.csv + tags.csv -> items with year, genre list and top-N tag list."""
        movies = self._read("movies.csv")
        tags = self._read("tags.csv").drop_nulls("tag")
        tag_lists = (
            tags.group_by("movieId")
            .agg(pl.col("tag"))
            .with_columns(
                pl.col("tag").map_elements(
                    lambda xs: top_tags(list(xs), self.cfg.tags_top_n), return_dtype=pl.List(pl.String)
                )
            )
            .rename({"tag": "tags"})
        )
        rows = []
        for movie_id, raw_title, genres in movies.iter_rows():
            title, year = parse_title_year(raw_title)
            g = [] if genres == "(no genres listed)" else genres.split("|")
            rows.append({"item_id": movie_id, "title": title, "year": year, "genres": g})
        items = pl.DataFrame(
            rows,
            schema={"item_id": pl.Int64, "title": pl.String, "year": pl.Int64, "genres": pl.List(pl.String)},
        )
        out = items.join(tag_lists.rename({"movieId": "item_id"}), on="item_id", how="left")
        return out.with_columns(pl.col("tags").fill_null([])).select(
            "item_id", "title", "year", "genres", "tags"
        ).with_columns(pl.col("tags").cast(pl.List(pl.String)))
