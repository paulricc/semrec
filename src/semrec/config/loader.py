"""Layered YAML loading: component files -> profile -> CLI ``--set`` overrides."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import yaml

from semrec.config.schema import Config, ServeConfig

# Component key in a profile's ``components`` map -> (config subdir, target config key).
COMPONENTS: dict[str, tuple[str, str]] = {
    "data": ("data", "data"),
    "sid": ("sid", "sid"),
    "llm": ("model", "llm"),
    "sasrec": ("model", "sasrec"),
    "ease": ("model", "ease"),
    "serve": ("serve", "serve"),
}


def config_root() -> Path:
    """Directory holding ``profiles/`` etc. Overridable via ``SEMREC_CONFIG_DIR``."""
    env = os.environ.get("SEMREC_CONFIG_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "configs"


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``over`` wins. Lists are replaced, not concatenated."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """Turn ``["train.lr=1e-4", "llm.tiny=true"]`` into a nested dict.

    Values are parsed as Python/YAML literals when possible, else kept as strings.
    """
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must look like key.sub=value, got {pair!r}")
        key, raw = pair.split("=", 1)
        try:
            value: Any = yaml.safe_load(raw)
        except yaml.YAMLError:
            try:
                value = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                value = raw
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def load_serve_config(path: Path | None = None) -> ServeConfig:
    """Serving settings from ``SEMREC_SERVE_CONFIG`` or ``configs/serve/default.yaml``."""
    env = os.environ.get("SEMREC_SERVE_CONFIG")
    p = path or (Path(env) if env else config_root() / "serve" / "default.yaml")
    return ServeConfig.model_validate(_read_yaml(p) if p.exists() else {})


def load_config(
    profile: str = "smoke",
    overrides: list[str] | None = None,
    root: Path | None = None,
) -> Config:
    """Resolve profile -> components -> overrides and validate (unknown keys rejected)."""
    root = root or config_root()
    prof = _read_yaml(root / "profiles" / f"{profile}.yaml")
    components: dict[str, str] = prof.pop("components", {})
    merged: dict[str, Any] = {}
    for comp, name in components.items():
        if comp not in COMPONENTS:
            raise ValueError(f"unknown component {comp!r}")
        subdir, target = COMPONENTS[comp]
        merged = deep_merge(merged, {target: _read_yaml(root / subdir / f"{name}.yaml")})
    merged = deep_merge(merged, prof)
    merged["profile"] = profile
    if overrides:
        merged = deep_merge(merged, parse_overrides(overrides))
    return Config.model_validate(merged)
