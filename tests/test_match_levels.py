"""Synthetic checks for the four retrieval levels and their scoring."""
from dataclasses import replace
import math

import numpy as np
import pytest

from test_retrieval import _mask, make_library, query_for
from matchcut_retriever.retrieval import _rerank, rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from matchcut_retriever.shape import HardLimits, Similarity, SoftParams, hard_match


def _level_weight(config, mode, weight):
    levels = dict(config.levels)
    levels[mode] = replace(levels[mode], cost_weight=weight)
    return replace(config, levels=levels)


def test_medium_zero_weight_reproduces_previous_hard_fixture(tmp_path):
    root = make_library(tmp_path / "old-hard", [
        ("q", 0, "disc"),
        ("shift", 0, "disc", (80, 120), (66, 40), 12),
        ("size", 0, "disc", (80, 120), (60, 40), 11),
    ])
    lib, query = query_for(root)
    config = _level_weight(RetrievalConfig(workers=1), "medium", 0.0)
    results = rank(lib, query, "medium", params=config, k=20)
    # Recorded from the previous hard implementation using these fixtures.
    assert [r.clip_id for r in results] == ["q", "shift", "size"]
    expected = [
        (1.0, Similarity(1.0, -math.pi / 120, 0.0, 0.0)),
        (1.0, Similarity(1.0, 0.0, -5.625, 0.0)),
        (0.9909297052154195, Similarity(1.057371263440564, -math.pi / 120, 0.0, 0.0)),
    ]
    for result, (iou, transform) in zip(results, expected):
        assert result.iou == pytest.approx(iou)
        assert tuple(result.transform.__dict__.values()) == pytest.approx(tuple(transform.__dict__.values()))
        assert result.geometric_score == pytest.approx(iou)


@pytest.mark.parametrize("mode", ["medium", "hard"])
def test_smaller_translation_and_scale_rank_first(tmp_path, mode):
    root = make_library(tmp_path / mode, [
        ("aligned", 0, "square", (80, 120), (60, 40), 20),
        ("shifted", 0, "square", (80, 120), (64, 40), 20),
        ("scaled", 0, "square", (80, 120), (60, 40), 19),
    ])
    lib, query = query_for(root)
    results = rank(lib, query, mode, params=RetrievalConfig(workers=1), k=20)
    by_id = {r.clip_id: r for r in results}
    assert set(by_id) == {"aligned", "shifted", "scaled"}
    assert results[0].clip_id == "aligned"
    assert by_id["aligned"].geometric_score > by_id["shifted"].geometric_score
    assert by_id["aligned"].geometric_score > by_id["scaled"].geometric_score
    for result in results:
        assert result.geometric_score == pytest.approx(result.iou - 0.1 * result.transform_cost)


def test_penalty_is_optimized_during_in_limit_search():
    query = _mask("square", (80, 120), (60, 40), 20)
    candidate = _mask("square", (80, 120), (66, 40), 20)
    raw = hard_match(query, candidate, HardLimits(), SoftParams(cost_weight=0))
    penalized = hard_match(query, candidate, HardLimits(), SoftParams(cost_weight=2))
    assert penalized.transform != raw.transform
    assert penalized.iou < raw.iou
    assert penalized.iou - 2 * penalized.cost > raw.iou - 2 * raw.cost
    assert penalized.score == pytest.approx(penalized.iou - 2 * penalized.cost)


def test_hard_excludes_scale_and_translation_medium_accepts(tmp_path):
    root = make_library(tmp_path / "limits", [
        ("query", 0, "square", (80, 120), (60, 40), 12),
        ("scale", 0, "square", (80, 120), (60, 40), 10),
        ("translation", 0, "square", (80, 120), (70, 40), 12),
    ])
    lib, query = query_for(root)
    config = RetrievalConfig(workers=1)
    medium = {r.clip_id for r in rank(lib, query, "medium", params=config, k=20)}
    hard = {r.clip_id for r in rank(lib, query, "hard", params=config, k=20)}
    assert {"query", "scale", "translation"} <= medium
    assert hard == {"query"}


def test_exact_in_place_filter_and_order(tmp_path):
    root = make_library(tmp_path / "exact", [
        ("aligned", 0, "square", (80, 120), (60, 40), 12),
        ("offset", 0, "square", (80, 120), (64, 40), 12),
        ("too_far", 0, "square", (80, 120), (73, 40), 12),
        ("too_large", 0, "square", (80, 120), (60, 40), 18),
    ])
    lib, query = query_for(root)
    results = rank(lib, query, "exact", params=RetrievalConfig(workers=1), k=20)
    assert [r.clip_id for r in results] == ["aligned", "offset"]
    for result in results:
        candidate = lib.mask(result.object_id)
        direct_iou = np.count_nonzero(query.mask & candidate) / np.count_nonzero(query.mask | candidate)
        assert result.iou == pytest.approx(direct_iou)
        assert result.geometric_score == pytest.approx(direct_iou)
        assert result.transform == Similarity()
        assert result.transform_cost == 0
        assert result.within_limits


def test_invalid_modes_rejected_by_rank_and_rerank(tmp_path):
    root = make_library(tmp_path / "invalid", [("q", 0, "disc")])
    lib, query = query_for(root)
    with pytest.raises(ValueError, match="soft.*medium.*hard.*exact"):
        rank(lib, query, "unknown", params=RetrievalConfig(workers=1))
    with pytest.raises(ValueError, match="soft.*medium.*hard.*exact"):
        _rerank(query.mask, [], "unknown", HardLimits(), SoftParams(), 1)


def test_exact_uses_hard_refinement_raster():
    import cv2
    from matchcut_retriever.shape import exact_match

    query = _mask("square", (200, 300), (150, 100), 35)
    candidate = _mask("square", (200, 300), (158, 100), 35)
    q_small = cv2.resize(query.astype(np.uint8), (160, 107), interpolation=cv2.INTER_NEAREST)
    c_small = cv2.resize(candidate.astype(np.uint8), (160, 107), interpolation=cv2.INTER_NEAREST)
    expected = np.count_nonzero(q_small & c_small) / np.count_nonzero(q_small | c_small)
    result = exact_match(query, candidate)
    assert result.iou == pytest.approx(expected)
    assert result.transform == Similarity()
    assert result.cost == 0 and result.within_limits


def test_exact_cover_fit_with_downsampled_raster():
    import cv2
    from matchcut_retriever.shape import exact_match

    query = _mask("disc", (200, 300), (150, 100), 30)
    candidate = _mask("disc", (200, 200), (100, 100), 20)
    # Cover-fit is 1.5x with a vertical crop of 50 query-frame pixels.
    # Construct that mapping on the same 160-pixel-long raster used in refinement.
    q_small = cv2.resize(query.astype(np.uint8), (160, 107), interpolation=cv2.INTER_NEAREST)
    c_small = cv2.resize(candidate.astype(np.uint8), (107, 107), interpolation=cv2.INTER_NEAREST)
    affine = np.array([[160 / 300 * 1.5 * 200 / 107, 0, 0],
                       [0, 1.5, -50 * 107 / 200]], dtype=np.float64)
    fitted = cv2.warpAffine(c_small, affine, (160, 107), flags=cv2.INTER_NEAREST, borderValue=0)
    expected = np.count_nonzero(q_small & fitted) / np.count_nonzero(q_small | fitted)
    assert exact_match(query, candidate).iou == pytest.approx(expected)


def test_exact_axis_margin_and_filters_before_shortlist(tmp_path):
    from test_language_filter import _labels, _metadata
    import json

    root = make_library(tmp_path / "filters", [
        ("foreign", 0, "bar"), ("nonsubject", 0, "bar"),
        ("eligible", 0, "bar"),
        ("rotated", 0, "bar", (80, 120), (60, 40), 12, 25),
    ])
    _labels(root, [("foreign", "speech", "fr"), ("nonsubject", "speech", "en"),
                   ("eligible", "speech", "en"), ("rotated", "speech", "en")])
    _metadata(root, 4)
    np.save(root / "index/subject.npy", np.array([0.9, 0.1, 0.9, 0.9], np.float16))
    (root / "index/subject.json").write_text(json.dumps({"generation": "fixture", "n_objects": 4}))
    lib, query = query_for(root)
    config = RetrievalConfig(workers=1)
    levels = dict(config.levels)
    levels["exact"] = replace(levels["exact"], coarse_n=1)
    results = rank(lib, query, "exact", params=replace(config, levels=levels), k=10)
    assert [r.clip_id for r in results] == ["eligible"]
    assert results.subject_filter == "applied"
    assert results.language_filter.startswith("applied")
    # With filters disabled and a full shortlist, the strong axis difference alone excludes it.
    levels["exact"] = replace(levels["exact"], coarse_n=10)
    unfiltered = rank(lib, query, "exact", params=replace(config, levels=levels,
                      min_subject_score=0, languages=()), k=10)
    assert {r.clip_id for r in unfiltered} == {"foreign", "nonsubject", "eligible"}


def test_dict_limit_overrides_preserve_level_and_are_ignored_for_exact(tmp_path):
    root = make_library(tmp_path / "overrides", [
        ("query", 0, "square", (80, 120), (60, 40), 12),
        ("translate", 0, "square", (80, 120), (70, 40), 12),
        ("scale", 0, "square", (80, 120), (60, 40), 10),
    ])
    lib, query = query_for(root)
    params = {"workers": 1, "hard_limits": {"max_translate_frac": .1}}
    ids = {r.clip_id for r in rank(lib, query, "hard", params=params, k=20)}
    assert ids == {"query", "translate"}  # Hard scale preset survives a translation-only override.
    identity = rank(lib, query, "exact", params=params, k=20)
    assert all(r.transform == Similarity() and r.transform_cost == 0 for r in identity)
    # The legacy dict coarse override applies to medium only.
    assert len(rank(lib, query, "medium", params={"workers": 1, "hard_coarse_n": 1}, k=20)) == 1
