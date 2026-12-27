import pytest
from pydantic import ValidationError

from semrec.config import load_config, parse_overrides
from semrec.config.schema import Config


def test_overrides_applied() -> None:
    cfg = load_config("smoke", ["llm.lr=0.5", "sid.method=random", "eval.ks=[5,10]"])
    assert cfg.llm.lr == 0.5 and cfg.sid.method == "random" and cfg.eval.ks == [5, 10]


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config("smoke", ["llm.not_a_field=1"])
    with pytest.raises(ValidationError):
        Config.model_validate({"bogus": 1})


def test_bad_override_syntax() -> None:
    with pytest.raises(ValueError, match="key.sub=value"):
        parse_overrides(["nokeyvalue"])


def test_profiles_load_and_layering() -> None:
    smoke, dev, full = (load_config(p) for p in ("smoke", "dev", "full"))
    assert smoke.llm.tiny and not dev.llm.tiny and full.llm.base_model == "Qwen/Qwen3-0.6B"
    assert dev.data.name == "ml-32m" and dev.llm.base_model.startswith("HuggingFaceTB")
    assert full.data.n_users == 50000


def test_unknown_profile() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("nope")


def test_dev_history_shares_data_and_sids_with_dev() -> None:
    """The follow-up must differ from ``dev`` only in training and evaluation, never in the data."""
    dev, new = load_config("dev"), load_config("dev_history")
    assert (new.data, new.items, new.sid, new.ease, new.seed) == (dev.data, dev.items, dev.sid, dev.ease, dev.seed)
    assert new.llm.base_model == dev.llm.base_model and new.llm.loss_on_history and not dev.llm.loss_on_history
    # validation users are a seeded draw of this size, so these are the ones dev tunes EASE and SASRec on
    assert new.llm.val_users == dev.eval.max_users
    window_tokens = (new.llm.max_prompt_items + 1) * (new.sid.levels + 3)
    assert window_tokens + 20 < new.llm.max_seq_len
