from dataclasses import replace

import pytest

from matchcut_retriever.retrieval_config import (
    MATCH_MODES, RetrievalConfig, load_retrieval_config, override_config,
)


def test_default_and_file_level_presets(tmp_path):
    defaults = load_retrieval_config(tmp_path / "missing.toml")
    assert defaults.limits_for("medium").max_scale == 1.25
    assert defaults.limits_for("hard").max_scale == 1.11
    assert [defaults.coarse_n_for(mode) for mode in MATCH_MODES] == [2000, 500, 1000, 1000]
    path = tmp_path / "levels.toml"
    path.write_text('''[retrieval.levels.medium]
max_rot_deg = 4.0
coarse_n = 42
cost_weight = 0.2
[retrieval.levels.hard]
min_scale = 0.95
[retrieval.levels.exact]
exact_max_area_ratio = 1.5
''')
    config = load_retrieval_config(path)
    assert config.limits_for("medium").max_rot_deg == 4.0
    assert config.coarse_n_for("medium") == 42
    assert config.level_for("medium").cost_weight == .2
    assert config.limits_for("hard").min_scale == .95
    assert config.level_for("exact").exact_max_area_ratio == 1.5
    changed = replace(config, levels={**config.levels, "medium": replace(config.levels["medium"], coarse_n=7)})
    assert changed.coarse_n_for("medium") == 7


def test_legacy_limits_and_coarse_alias(tmp_path):
    path = tmp_path / "legacy.toml"
    path.write_text('''[retrieval]
hard_coarse_n = 33
[retrieval.hard_limits]
max_rot_deg = 8
[retrieval.soft_params]
cost_weight = 0.3
''')
    config = load_retrieval_config(path)
    assert config.coarse_n_for("medium") == 33
    assert config.coarse_n_for("hard") == 1000
    assert config.limits_for("hard").max_rot_deg == 8
    assert config.limits_for("hard").min_scale == .9
    assert config.soft_params.cost_weight == .3
    changed = override_config(config, max_translate_frac=.2)
    assert changed.limits_for("hard").max_translate_frac == .2
    assert changed.limits_for("exact").max_translate_frac == 0
    with pytest.raises(ValueError, match="soft, medium, hard, exact"):
        config.level_for("other")


def test_selftest_and_human_eval_accept_all_levels(tmp_path):
    from matchcut_retriever.selftest import run_selftest
    from matchcut_retriever.human_eval import pool_results
    from test_selftest import _build

    root = _build(tmp_path / "library")
    summary = run_selftest(root, tmp_path / "selftest", n=1, mask_source="gt",
                           modes=MATCH_MODES, k_max=2, device="cpu", workers=1)
    assert set(summary["modes"]["gt"]) == set(MATCH_MODES)
    assert set(summary["level_presets"]) == set(MATCH_MODES)
    # An empty query manifest still exercises validation for the pool entry point.
    rankings, _ = pool_results(tmp_path / "eval", library_root=root, modes=MATCH_MODES)
    assert rankings == {}
    with pytest.raises(ValueError, match="soft, medium, hard, exact"):
        pool_results(tmp_path / "eval", library_root=root, modes=("invalid",))
