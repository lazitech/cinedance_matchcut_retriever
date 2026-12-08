"""Lightweight language-label loading and clip eligibility (no detector models)."""

from pathlib import Path

import pandas as pd


def read_clip_languages(root: Path, object_clip_ids):
    """Return clip labels, validity and a reason without loading feature arrays."""
    path = Path(root) / "clip_language.csv"
    if not path.is_file():
        return {}, "absent", "clip_language.csv missing; run python -m matchcut_retriever.language"
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not {"clip_id", "category", "lang"} <= set(frame.columns):
            return {}, "stale", "clip_language.csv lacks required columns: clip_id, category, lang"
        if frame.clip_id.duplicated().any() or frame.clip_id.eq("").any():
            return {}, "stale", "clip_language.csv has duplicate or empty clip IDs"
        labels = dict(zip(frame.clip_id, zip(frame.category, frame.lang)))
        missing = int((~pd.Index(object_clip_ids).unique().isin(frame.clip_id)).sum())
        if missing:
            return labels, "stale", f"{missing} clips with objects missing from clip_language.csv; rerun language labeling"
        curated_path = Path(root) / "curated_clips.txt"
        if curated_path.is_file():
            curated = {line.strip() for line in curated_path.read_text(encoding="utf-8").splitlines() if line.strip()}
            for clip_id in curated.intersection(labels):
                labels[clip_id] = ("curated", labels[clip_id][1])
        return labels, "valid", "ok"
    except Exception as exc:
        # Parser exceptions can contain source rows; never include dataset text.
        return {}, "stale", f"clip_language.csv unreadable ({type(exc).__name__})"


def passing_clip_ids(labels, languages, keep_no_speech=False):
    """Resolve clip eligibility once, before vectorized per-object membership."""
    allowed = set(languages)
    return {
        clip_id for clip_id, (category, lang) in labels.items()
        if category == "curated"
        or (category in {"speech", "short"} and lang in allowed)
        or (category == "no_speech" and keep_no_speech)
    }
