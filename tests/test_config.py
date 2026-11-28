import pytest

from publens_ws3.config import load_config, load_dotenv

from .conftest import ROOT


def test_defaults_come_from_default_toml():
    cfg = load_config(use_env=False)
    assert cfg.generation.top_k == 8
    assert cfg.verifier.model.startswith("MoritzLaurer/DeBERTa-v3-large")
    assert cfg.llm.provider == "openai_compatible"


def test_preset_layers_on_top_of_defaults():
    cfg = load_config(ROOT / "configs" / "offline.toml", use_env=False)
    assert cfg.llm.provider == "mock" and cfg.verifier.scorer == "lexical"
    assert cfg.generation.top_k == 8                  # untouched values keep their defaults
    inj = load_config(ROOT / "configs" / "offline_inject.toml", use_env=False)
    assert inj.llm.extra_body["mock_inject"] == ["bad_pmid", "overclaim", "uncited"]


def test_overrides_are_typed():
    cfg = load_config(overrides=["verifier.threshold=0.65", "generation.top_k=5",
                                 "verifier.combine_citations=false",
                                 'llm.extra_body={"reasoning_effort": "low"}'], use_env=False)
    assert cfg.verifier.threshold == 0.65 and cfg.generation.top_k == 5
    assert cfg.verifier.combine_citations is False
    assert cfg.llm.extra_body == {"reasoning_effort": "low"}


def test_unknown_keys_fail_loudly():
    with pytest.raises(KeyError, match="Valid keys"):
        load_config(overrides=["verifier.treshold=0.6"], use_env=False)


def test_env_and_dotenv(tmp_path, monkeypatch):
    import os
    # work on a private copy of the environment so nothing leaks into other tests
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items()
                                        if k not in ("LLM_MODEL", "WS3_TEST_KEY")})
    env = tmp_path / ".env"
    env.write_text('# comment\nWS3_TEST_KEY="abc123"\nexport LLM_MODEL=my-model\n')
    load_dotenv(env)
    assert os.environ["WS3_TEST_KEY"] == "abc123"
    assert load_config().llm.model == "my-model"
