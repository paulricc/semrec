"""Pydantic schemas for every configurable field.

Why: unknown keys are rejected (``extra="forbid"``) so a typo in YAML or ``--set`` fails at
load time instead of silently falling back to a default.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class DataConfig(_Base):
    """Dataset ingestion, filtering and splitting."""

    adapter: Literal["movielens", "synthetic"] = "synthetic"
    name: str = "synthetic"
    url: str = ""
    sha256: str = Field("", description="Expected SHA256 of the downloaded archive.")
    raw_dir: str = "data/raw"
    min_rating: float | None = Field(None, description="Drop interactions rated below this.")
    k_core: int = Field(5, ge=1, description="Iterative k-core for users and items.")
    n_users: int | None = Field(None, description="Seeded user subsample; None keeps all.")
    max_history: int = Field(50, ge=1)
    tags_top_n: int = Field(10, ge=0)
    # Synthetic generator parameters (ignored by other adapters).
    syn_users: int = 400
    syn_items: int = 240
    syn_clusters: int = 8
    syn_len_min: int = 12
    syn_len_max: int = 30
    syn_noise: float = 0.15
    cold_threshold: int = Field(5, description="Target with <= this many train interactions is cold.")
    head_fraction: float = Field(0.2, description="Top fraction of items by popularity = head.")


class ItemsConfig(_Base):
    """Item text template and embedding model."""

    template_version: str = "v1"
    template: str = "Title: {title}. Year: {year}. Genres: {genres}. Tags: {tags}."
    embed_model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 128
    # "hash" is an offline, dependency-free embedder used by tests and the smoke profile.
    embed_backend: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    hash_dim: int = 64


class SIDConfig(_Base):
    """Semantic ID construction."""

    method: Literal["rqvae", "rkmeans", "random"] = "rqvae"
    levels: int = Field(3, ge=1)
    codebook_size: int = Field(256, ge=2)
    hidden_dims: list[int] = Field(default_factory=lambda: [512, 256])
    latent_dim: int = 64
    epochs: int = 200
    batch_size: int = 512
    lr: float = 1e-3
    beta: float = 0.25
    dead_code_steps: int = Field(50, description="Reseed codes unused for this many steps.")
    kmeans_iters: int = 25


class EvalConfig(_Base):
    """Shared evaluation protocol."""

    ks: list[int] = Field(default_factory=lambda: [10, 50])
    max_users: int | None = Field(None, description="Seeded cap on evaluated users, same for all models.")
    bootstrap_resamples: int = 1000
    split: Literal["loo", "temporal"] = "loo"
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])
    generative_seeds: list[int] | None = Field(
        None, description="Seeds of the generative model when they differ from ``seeds``; None uses ``seeds``."
    )
    eval_batch_size: int = 8
    latency_requests: int = 20

    def hash_view(self) -> dict[str, Any]:
        """Fields that identify a stage. Seeds are left out: each run is hashed with its own."""
        return self.model_dump(exclude={"seeds", "generative_seeds"})


class EASEConfig(_Base):
    """EASE baseline."""

    lambdas: list[float] = Field(default_factory=lambda: [10.0, 100.0, 500.0, 1000.0])
    max_items: int = Field(20000, description="Restrict to the top-N popular items beyond this.")


class SASRecConfig(_Base):
    """SASRec baseline."""

    hidden: int = 64
    layers: int = 2
    heads: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    epochs: int = 30
    batch_size: int = 256
    patience: int = 5
    max_len: int = 50
    weight_decay: float = 0.0
    init_std: float = Field(
        0.02, description="Std of the initial item and position embeddings (PyTorch's 1.0 does not train)"
    )
    device: str = Field("auto", description="auto | cpu | cuda | mps")


class LLMConfig(_Base):
    """Generative recommender: base LM, prompts, two-phase training, decoding."""

    base_model: str = "Qwen/Qwen3-0.6B"
    # When set, build a randomly initialised tiny LM from scratch (no download).
    tiny: bool = False
    tiny_layers: int = 2
    tiny_hidden: int = 64
    tiny_heads: int = 2
    dtype: Literal["float32", "bfloat16"] = "float32"
    device: str = "auto"
    amp: bool = Field(False, description="bf16 autocast with fp32 master weights (accelerators only).")
    gradient_checkpointing: bool = False
    lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    include_titles_in_history: bool = False
    phase1: bool = True
    phase1_ratio_title2sid: float = 0.5
    phase1_epochs: float = 1.0
    phase2_epochs: float = 1.0
    max_examples_per_user: int = 10
    loss_on_history: bool = Field(
        False,
        description="Phase 2 predicts every item of every history (windows of max_prompt_items + 1 items) "
        "instead of max_examples_per_user sampled ones. The prompt is then the bare history, which the model continues.",
    )
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    batch_size: int = 16
    grad_accum: int = 1
    max_prompt_items: int = 20
    max_seq_len: int = Field(256, description="Tokens per training example; longest prompt prefix is cut first.")
    eval_every: int = 200
    val_users: int = 100
    resume: bool = True
    extra_beams: int = Field(20, description="num_beams = k + extra_beams.")
    decode_k: int = 50
    infer_batch_size: int = 8

    @model_validator(mode="after")
    def _titles_need_sampled_examples(self) -> Self:
        if self.loss_on_history and self.include_titles_in_history:
            raise ValueError("loss_on_history does not support include_titles_in_history")
        return self

    def hash_view(self) -> dict[str, Any]:
        """Fields that identify a stage. ``loss_on_history`` was added after the first experiment
        and is left out when off, so that the finished runs keep their hashes."""
        return self.model_dump(exclude=None if self.loss_on_history else {"loss_on_history"})


class ServeConfig(_Base):
    """HTTP service settings."""

    host: str = "0.0.0.0"
    port: int = 8000
    model_dir: str = Field("", description="Packaged model dir; SEMREC_MODEL_DIR overrides.")
    timeout_s: float = 2.0
    max_history: int = 100
    fallback_enabled: bool = True


class JudgeConfig(_Base):
    """LLM-as-judge evaluation of recommendation lists."""

    backend: Literal["heuristic", "ollama", "anthropic"] = "heuristic"
    model: str = "llama3.1:8b"
    n_users: int = 50
    list_len: int = 5
    history_len: int = 10
    temperature: float = 0.0
    max_retries: int = 2
    ollama_url: str = "http://localhost:11434"
    human_labels: str = Field("", description="Optional CSV of human preference labels for calibration.")


class Config(_Base):
    """Root config. One resolved ``Config`` drives a whole pipeline run."""

    profile: str = "smoke"
    seed: int = 0
    artifacts_dir: str = "artifacts"
    artifacts_mirror_dir: str = Field(
        "", description="Second copy of finished stages, e.g. on a mounted Google Drive; empty disables it."
    )
    reports_dir: str = "reports"
    data: DataConfig = Field(default_factory=DataConfig)
    items: ItemsConfig = Field(default_factory=ItemsConfig)
    sid: SIDConfig = Field(default_factory=SIDConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    ease: EASEConfig = Field(default_factory=EASEConfig)
    sasrec: SASRecConfig = Field(default_factory=SASRecConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
