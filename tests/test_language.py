import csv
import json
import logging
from types import SimpleNamespace

import pytest

from matchcut_retriever import language


class FakeDetector:
    def detect(self, text):
        return "fr" if "bonjour" in text.lower() else "en"

    def english_confidence(self, text):
        return 0.87654


def test_classify_transcript_rules():
    detector = FakeDetector()
    for transcript in ([], [{"text": "  "}], [{"text": "123 !"}]):
        row = language.classify_transcript(transcript, detector)
        assert row["category"] == "no_speech" and row["lang"] == ""
    row = language.classify_transcript([{"text": "This is a sufficiently long English sentence."}], detector)
    assert row["category"] == "speech" and row["lang"] == "en" and row["en_conf"] == 0.877
    for text, code in (("안녕하세요", "ko"), ("こんにちは", "ja"), ("你好世界", "zh")):
        row = language.classify_transcript([{"text": text}], detector)
        assert (row["category"], row["lang"]) == ("short", code)
    assert language.classify_transcript([{"text": "hello"}], detector)["lang"] == "en"
    assert language.classify_transcript([{"text": "hello・world"}], detector)["lang"] == "en"
    assert language.classify_transcript([{"text": "hello･world"}], detector)["lang"] == "en"
    assert language.classify_transcript([{"text": "a〇"}], detector)["lang"] == "zh"
    assert language.classify_transcript([{"text": "한かな漢"}], detector)["lang"] == "ko"
    assert language.classify_transcript([{"text": "かな漢"}], detector)["lang"] == "ja"
    row = language.classify_transcript([{"text": "abcdefgh"}, {"text": "bonjour bonjour"}, {"text": "hey"}], detector)
    assert row["n_segments"] == 3
    assert row["en_seg_frac"] == 8 / (8 + 14)
    assert language.classify_transcript([{"text": "hello"}], detector)["en_seg_frac"] == ""


def test_cli_labels_in_order_and_summarizes(tmp_path, monkeypatch, capsys, caplog):
    root = tmp_path / "library"
    root.mkdir()
    ann = tmp_path / "annotations"
    ann.mkdir()
    (root / "clips.txt").write_text("b\na\nc\n")
    (ann / "a.json").write_text(json.dumps({"transcript": []}))
    (ann / "b.json").write_text(json.dumps({"transcript": [{"text": "hello"}]}))
    monkeypatch.setattr(language, "load_paths", lambda _: SimpleNamespace(library_root=root, annotation_dir=ann))
    monkeypatch.setattr(language, "load_retrieval_config", lambda: SimpleNamespace(languages=("en",), keep_no_speech=False))
    monkeypatch.setattr(language, "LinguaDetector", FakeDetector)
    with caplog.at_level(logging.INFO):
        language.main(["--config", "unused"])
    with (root / "clip_language.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == language.COLUMNS
        rows = list(reader)
    assert [r["clip_id"] for r in rows] == ["b", "a", "c"]
    assert [r["category"] for r in rows] == ["short", "no_speech", "missing"]
    out = capsys.readouterr().out
    assert "missing=1" in out and "short=1" in out and "Passing default config: 1/3" in out
    assert "Missing annotations: 1" in caplog.text
    assert not list(root.glob(".clip_language.*.tmp"))


def test_atomic_cleanup_on_failure(tmp_path, monkeypatch):
    root = tmp_path / "library"
    root.mkdir()
    ann = tmp_path / "annotations"
    ann.mkdir()
    (root / "clips.txt").write_text("one\n")
    (ann / "one.json").write_text(json.dumps({"transcript": [{"text": "hello"}]}))
    destination = root / "clip_language.csv"
    destination.write_text("original\n")
    def fail(*args):
        raise OSError("injected replacement failure")
    monkeypatch.setattr(language.os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        language.label_library(root, ann, FakeDetector(), SimpleNamespace(languages=("en",), keep_no_speech=False))
    assert destination.read_text() == "original\n"
    assert not list(root.glob(".clip_language.*.tmp"))
