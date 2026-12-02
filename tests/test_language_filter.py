import json
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from matchcut_retriever.library import _summary, build_pca
from matchcut_retriever.retrieval import Library, rank
from matchcut_retriever.retrieval_config import RetrievalConfig, load_retrieval_config, override_config
from test_retrieval import make_library, query_for


def _labels(root, rows):
    pd.DataFrame(rows, columns=["clip_id", "category", "lang"]).to_csv(
        root / "clip_language.csv", index=False
    )


def _metadata(root, count):
    path = root / "index/meta.json"
    meta = json.loads(path.read_text())
    meta.update(generation="fixture", n_objects=count, bytes={
        name: (root / name).stat().st_size for name in (
            "objects.parquet", "index/masks.bin", "index/shape_fp.npy", "index/clip_emb.npy"
        )
    })
    path.write_text(json.dumps(meta))


def test_language_label_status_and_cached_mask(tmp_path):
    root = make_library(tmp_path, [("a", 0, "disc"), ("b", 0, "square")])
    assert Library.load(root).language_status == "absent"
    _labels(root, [("a", "speech", "en"), ("b", "no_speech", "")])
    library = Library.load(root)
    assert library.language_status == "valid"
    mask = library.language_mask(("en",), False)
    assert mask.tolist() == [True, False]
    assert library.language_mask(("en",), False) is mask
    assert library.language_mask(("en",), True).tolist() == [True, True]

    _labels(root, [("a", "speech", "en")])
    stale = Library.load(root)
    assert stale.language_status == "stale" and "1" in stale.language_status_reason
    (root / "clip_language.csv").write_text("clip_id,category\na,speech\nb,speech\n")
    assert Library.load(root).language_status == "stale"


@pytest.mark.parametrize("mode", ["soft", "medium", "hard", "exact"])
@pytest.mark.parametrize("coarse_method", ["exact", "pca"])
def test_language_filter_precedes_shortlist(tmp_path, mode, coarse_method):
    root = make_library(tmp_path, [("best", 0, "disc"), ("english", 0, "square", (80, 120), (60, 40), 11)])
    _labels(root, [("best", "speech", "fr"), ("english", "short", "en")])
    _metadata(root, 2)
    if coarse_method == "pca":
        build_pca(root, dim=2)
    library, query = query_for(root)
    cfg = RetrievalConfig(workers=1, coarse_n=1, coarse_method=coarse_method,
                          pca_shortlist_factor=1, min_subject_score=0, languages=("en",))
    cfg = replace(cfg, levels={name: replace(level, coarse_n=1) for name, level in cfg.levels.items()})
    results = rank(library, query, mode, params=cfg, k=1)
    assert results and results[0].clip_id == "english"
    assert results.language_filter.startswith("applied: en")
    assert results[0].to_dict()["clip_lang"] == "en"
    unfiltered = rank(library, query, mode, params=override_config(cfg, languages=()), k=1)
    assert unfiltered[0].clip_id == "best" and unfiltered.language_filter == "off"
    assert unfiltered[0].to_dict()["clip_lang"] == "fr"


def test_no_speech_and_subject_filter_combine(tmp_path):
    root = make_library(tmp_path, [("foreign", 0, "disc"), ("quiet", 0, "disc"),
                                   ("nonsubject", 0, "disc"), ("eligible", 0, "disc")])
    _labels(root, [("foreign", "speech", "fr"), ("quiet", "no_speech", ""),
                   ("nonsubject", "speech", "en"), ("eligible", "speech", "en")])
    _metadata(root, 4)
    np.save(root / "index/subject.npy", np.array([0.9, 0.9, 0.1, 0.9], np.float16))
    (root / "index/subject.json").write_text(json.dumps({"generation": "fixture", "n_objects": 4}))
    library, query = query_for(root)
    cfg = RetrievalConfig(workers=1, coarse_n=1, min_subject_score=0.5, languages=("en",))
    result = rank(library, query, params=cfg, k=1)
    assert result[0].clip_id == "eligible"
    result = rank(library, query, params=override_config(cfg, keep_no_speech=True), k=1)
    assert result[0].clip_id == "quiet"
    assert result[0].to_dict()["clip_lang"] in (None, "")


def test_unavailable_filter_warns_and_leaves_candidates(tmp_path, caplog):
    root = make_library(tmp_path, [("best", 0, "disc"), ("other", 0, "square")])
    _labels(root, [("other", "speech", "en")])
    library, query = query_for(root)
    with caplog.at_level(logging.WARNING):
        results = rank(library, query, params=RetrievalConfig(
            workers=1, coarse_n=1, min_subject_score=0, languages=("en",)), k=1)
    assert results[0].clip_id == "best"
    assert results.language_filter.startswith("unavailable:")
    assert "language" in caplog.text.lower()


@pytest.mark.parametrize("languages", [[" EN ", "", "Fr"], " EN, ,Fr "])
def test_language_config_and_dict_parameters(tmp_path, languages):
    config = override_config(RetrievalConfig(), languages=languages, keep_no_speech=True)
    assert config.languages == ("en", "fr") and config.keep_no_speech
    root = make_library(tmp_path, [("best", 0, "disc"), ("french", 0, "square")])
    _labels(root, [("best", "speech", "de"), ("french", "speech", "fr")])
    library, query = query_for(root)
    results = rank(library, query, params={"languages": languages, "workers": 1,
                                           "coarse_n": 1, "min_subject_score": 0}, k=1)
    assert results[0].clip_id == "french"


def test_stats_reports_language_coverage(tmp_path):
    root = make_library(tmp_path, [("a", 0, "disc"), ("a", 1, "disc"), ("b", 0, "square")])
    absent = _summary(root)
    assert absent["language_status"] == "absent"
    assert absent["language_passing_clips"] is None
    _labels(root, [("a", "speech", "en"), ("b", "speech", "fr")])
    stats = _summary(root)
    assert stats["language_status"] == "valid"
    assert stats["language_passing_clips"] == 1
    assert stats["language_passing_objects"] == 2


def test_english_default_survives_omitted_config_and_overrides(tmp_path):
    path = tmp_path / "retrieval.toml"
    path.write_text("[retrieval]\nworkers = 1\n")
    assert RetrievalConfig().languages == ("en",)
    config = load_retrieval_config(path)
    assert config.languages == ("en",)
    assert load_retrieval_config(tmp_path / "absent.toml").languages == ("en",)
    assert override_config(config, k=1).languages == ("en",)
    assert override_config(config, languages=None).languages == ("en",)
    for explicit_empty in ([], (), ""):
        assert override_config(config, languages=explicit_empty).languages == ()
    path.write_text("[retrieval]\nlanguages = []\n")
    assert load_retrieval_config(path).languages == ()
    assert override_config(load_retrieval_config(path), k=1).languages == ()


def test_default_filter_and_explicit_empty_dict_parameters(tmp_path):
    root = make_library(tmp_path, [("best", 0, "disc"), ("english", 0, "square")])
    _labels(root, [("best", "speech", "fr"), ("english", "speech", "en")])
    library, query = query_for(root)
    params = {"workers": 1, "coarse_n": 1, "min_subject_score": 0}
    results = rank(library, query, params=params, k=1)
    assert results[0].clip_id == "english"
    for explicit_empty in ([], (), ""):
        results = rank(library, query, params={**params, "languages": explicit_empty}, k=1)
        assert results[0].clip_id == "best" and results.language_filter == "off"


def test_default_filter_without_labels_remains_available_for_queries(tmp_path):
    root = make_library(tmp_path, [("best", 0, "disc"), ("other", 0, "square")])
    library, query = query_for(root)
    results = rank(library, query, params=RetrievalConfig(
        workers=1, coarse_n=1, min_subject_score=0), k=1)
    assert results[0].clip_id == "best"
    assert results.language_filter.startswith("unavailable:")
