import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from matchcut_retriever.language import label_library
from matchcut_retriever.language_filter import read_clip_languages, passing_clip_ids
from matchcut_retriever.retrieval import rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from test_language import FakeDetector
from test_language_filter import _labels, _metadata
from test_retrieval import make_library, query_for


def test_curated_clips_pass_language_but_not_subject_filter(tmp_path):
    root = make_library(tmp_path, [(name, 0, "disc") for name in
                                   ("chinese", "quiet", "low_subject", "other_chinese", "english")])
    _labels(root, [("chinese", "speech", "zh"), ("quiet", "no_speech", ""),
                   ("low_subject", "speech", "zh"), ("other_chinese", "speech", "zh"),
                   ("english", "speech", "en")])
    original_csv = (root / "clip_language.csv").read_bytes()
    (root / "curated_clips.txt").write_text("chinese\nquiet\nlow_subject\n")
    _metadata(root, 5)
    np.save(root / "index/subject.npy", np.array([0.9, 0.9, 0.1, 0.9, 0.9], np.float16))
    (root / "index/subject.json").write_text(json.dumps({"generation": "fixture", "n_objects": 5}))
    library, query = query_for(root)
    results = rank(library, query, params=RetrievalConfig(
        workers=1, coarse_n=10, min_subject_score=0.5, languages=("en",)), k=10)
    assert {r.clip_id for r in results} == {"chinese", "quiet", "english"}
    assert library.clip_language["chinese"] == ("curated", "zh")
    assert (root / "clip_language.csv").read_bytes() == original_csv


def test_absent_allowlist_and_incomplete_csv(tmp_path):
    _labels(tmp_path, [("chinese", "speech", "zh"), ("english", "speech", "en")])
    labels, status, _ = read_clip_languages(tmp_path, ["chinese", "english"])
    assert status == "valid" and passing_clip_ids(labels, ("en",)) == {"english"}
    (tmp_path / "curated_clips.txt").write_text("chinese\nmissing\n")
    _, status, _ = read_clip_languages(tmp_path, ["chinese", "english", "missing"])
    assert status == "stale"


def test_relabel_keeps_curated_membership_without_changing_labels(tmp_path):
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    (tmp_path / "clips.txt").write_text("quiet\nchinese\n")
    (tmp_path / "curated_clips.txt").write_text("quiet\nchinese\n")
    (annotations / "quiet.json").write_text(json.dumps({"transcript": []}))
    (annotations / "chinese.json").write_text(json.dumps({"transcript": [{"text": "你好世界"}]}))
    for _ in range(2):
        label_library(tmp_path, annotations, FakeDetector(), SimpleNamespace(languages=("en",), keep_no_speech=False))
        rows = pd.read_csv(tmp_path / "clip_language.csv", dtype=str, keep_default_na=False).set_index("clip_id")
        assert rows.loc["quiet", "category"] == "no_speech"
        assert rows.loc["chinese", "lang"] == "zh"
        labels, status, _ = read_clip_languages(tmp_path, ["quiet", "chinese"])
        assert status == "valid" and passing_clip_ids(labels, ("en",)) == {"quiet", "chinese"}
