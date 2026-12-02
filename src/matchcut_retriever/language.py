"""Label clips by transcript language for query-time filtering."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import tempfile
from collections import Counter
from pathlib import Path

from .config import load_paths
from .retrieval_config import load_retrieval_config

LOGGER = logging.getLogger(__name__)

COLUMNS = ("clip_id", "category", "lang", "letters", "n_segments", "en_conf", "en_seg_frac")


class LinguaDetector:
    """Adapter around Lingua, loading its models only when instantiated."""

    def __init__(self):
        try:
            from lingua import Language, LanguageDetectorBuilder
        except ImportError as exc:
            raise RuntimeError("Language labeling requires the 'lang' extra (lingua-language-detector).") from exc
        self._english = Language.ENGLISH
        self._detector = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

    def detect(self, text: str) -> str:
        language = self._detector.detect_language_of(text)
        return language.iso_code_639_1.name.lower() if language is not None else "unknown"

    def english_confidence(self, text: str) -> float:
        return self._detector.compute_language_confidence(text, self._english)


def _letters(text: str) -> int:
    return sum(char.isalpha() for char in text)


def _short_script(text: str) -> str | None:
    # Prioritize Hangul, then Kana, then Han, including common extension blocks.
    codepoints = [ord(char) for char in text if char.isalpha() or char == "〇"]
    if any(0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F or
           0xA960 <= cp <= 0xA97F or 0xAC00 <= cp <= 0xD7FF for cp in codepoints):
        return "ko"
    if any(0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or
           0x1B000 <= cp <= 0x1B16F or 0xFF65 <= cp <= 0xFF9F for cp in codepoints):
        return "ja"
    if any(cp == 0x3007 or 0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF or
           0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x323AF for cp in codepoints):
        return "zh"
    return None


def classify_transcript(transcript: list[dict], detector) -> dict:
    """Classify stripped transcript text and record confidence diagnostics."""
    segments = [value.strip() for item in (transcript or []) if isinstance(item, dict)
                for value in [item.get("text")] if isinstance(value, str) and value.strip()]
    text = " ".join(segments)
    count = _letters(text)
    if not count:
        return {"category": "no_speech", "lang": "", "letters": 0,
                "n_segments": len(segments), "en_conf": "", "en_seg_frac": ""}
    lang = detector.detect(text) or "unknown"
    if count < 20:
        lang = _short_script(text) or lang
    segment_counts = [(segment, _letters(segment)) for segment in segments]
    qualifying = [(segment, n) for segment, n in segment_counts if n >= 8]
    total = sum(n for _, n in qualifying)
    english = sum(n for segment, n in qualifying if detector.detect(segment) == "en")
    return {"category": "short" if count < 20 else "speech", "lang": lang.lower(),
            "letters": count, "n_segments": len(segments),
            "en_conf": round(float(detector.english_confidence(text)), 3),
            "en_seg_frac": round(english / total, 3) if total else ""}


def label_library(root: str | Path, annotation_dir: str | Path, detector, config=None) -> dict:
    """Relabel every clip and atomically replace the language CSV."""
    root, annotation_dir = Path(root), Path(annotation_dir)
    clip_ids = [line.strip() for line in (root / "clips.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    config = config or load_retrieval_config()
    categories: Counter = Counter()
    languages: Counter = Counter()
    passing = 0
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=root,
                                         prefix=".clip_language.", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for i, clip_id in enumerate(clip_ids, 1):
                path = annotation_dir / f"{clip_id}.json"
                if path.is_file():
                    with path.open(encoding="utf-8") as source:
                        annotation = json.load(source)
                    row = classify_transcript(annotation.get("transcript") or [], detector)
                else:
                    row = {"category": "missing", "lang": "", "letters": 0,
                           "n_segments": 0, "en_conf": "", "en_seg_frac": ""}
                writer.writerow({"clip_id": clip_id, **row})
                categories[row["category"]] += 1
                if row["lang"]:
                    languages[row["lang"]] += 1
                if not config.languages or (row["category"] in ("speech", "short") and row["lang"] in config.languages) or (row["category"] == "no_speech" and config.keep_no_speech):
                    passing += 1
                if i % 2000 == 0:
                    LOGGER.info("Processed %d/%d clips", i, len(clip_ids))
        os.replace(tmp_path, root / "clip_language.csv")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    LOGGER.info("Missing annotations: %d", categories["missing"])
    print("Categories: " + ", ".join(f"{name}={count}" for name, count in sorted(categories.items())))
    print("Top languages: " + ", ".join(f"{name}={count}" for name, count in languages.most_common(10)))
    print(f"Passing default config: {passing}/{len(clip_ids)}")
    return {"categories": dict(categories), "languages": dict(languages), "passing": passing, "total": len(clip_ids)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Label library clips by transcript language")
    parser.add_argument("--config", required=True, help="machine paths TOML")
    parser.add_argument("--annotation-dir", help="override the configured annotation directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    paths = load_paths(args.config)
    label_library(paths.library_root, args.annotation_dir or paths.annotation_dir, LinguaDetector())


if __name__ == "__main__":
    main()
