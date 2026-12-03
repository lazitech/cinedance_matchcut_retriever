import pytest

from matchcut_retriever.retrieval_config import RetrievalConfig, load_retrieval_config, override_config
from matchcut_retriever.selftest import _validate_appearance_weights, build_parser


def test_appearance_defaults_and_toml_overrides(tmp_path):
    defaults = RetrievalConfig()
    assert (defaults.structure_weight, defaults.face_weight, defaults.pool_keys, defaults.rows_per_key) == (0.0, 0.6, 150, 3)
    path = tmp_path / "retrieval.toml"
    path.write_text('[retrieval.appearance]\nstructure_weight=0.7\nface_weight=0.0\npool_keys=12\nrows_per_key=2\nface_score_threshold=0.8\nface_missing_score=0.2\nface_model="model.onnx"\n')
    config = load_retrieval_config(path)
    assert (config.structure_weight, config.face_weight, config.pool_keys, config.rows_per_key) == (0.7, 0, 12, 2)
    assert (config.face_score_threshold, config.face_missing_score, config.face_model) == (0.8, 0.2, "model.onnx")
    updated = override_config(config, structure_weight=0, face_weight=0.4, pool_keys=7)
    assert (updated.structure_weight, updated.face_weight, updated.pool_keys) == (0, 0.4, 7)
    with pytest.raises(ValueError, match="pool_keys"):
        override_config(config, pool_keys=0)


def test_selftest_appearance_flags_and_compatibility():
    parser = build_parser()
    args = parser.parse_args(["--out", "out"])
    assert (args.structure_weight, args.face_weight) == (0, 0)
    args = parser.parse_args(["--out", "out", "--structure-weight", "0.4", "--face-weight", "0.8"])
    weights = {"structure_weight": args.structure_weight, "face_weight": args.face_weight}
    _validate_appearance_weights([{"appearance_weights": weights}], weights, "resume")
    with pytest.raises(ValueError, match="appearance weights"):
        _validate_appearance_weights([{"appearance_weights": weights}], {"structure_weight": 0, "face_weight": 0}, "merge")
    with pytest.raises(ValueError, match="appearance weights"):
        _validate_appearance_weights([{}], weights, "resume")


@pytest.mark.parametrize("field,value", [
    ("structure_weight", -0.1), ("face_weight", float("nan")),
    ("face_weight", float("inf")), ("pool_keys", 1.5), ("rows_per_key", 0),
    ("face_score_threshold", 1.1), ("face_missing_score", -0.1),
])
def test_invalid_appearance_config_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        override_config(RetrievalConfig(), **{field: value})


def test_fractional_pool_config_is_not_truncated(tmp_path):
    path = tmp_path / "retrieval.toml"
    path.write_text("[retrieval.appearance]\npool_keys = 2.5\n")
    with pytest.raises(ValueError, match="pool_keys"):
        load_retrieval_config(path)
