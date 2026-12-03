import json
from pathlib import Path

import numpy as np
import pytest

from matchcut_retriever.models import Detection
from matchcut_retriever import selftest
from matchcut_retriever.selftest import (
    choose_interior_click,
    main,
    perturb_image_mask,
    run_selftest,
    sample_object_ids,
    summarize_records,
)
from matchcut_retriever.library import LibraryBuilder, consolidate
from test_library import FakeEmbedder, FakeSegmenter, _make_root


def _build(tmp_path):
    root = _make_root(tmp_path, clips=("a", "b"), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("mask2former", "thing"), FakeSegmenter("sam2_auto")], FakeEmbedder()).process_clips(["a", "b"])
    consolidate(root)
    return root


def test_perturb_identity_and_consistent_transform():
    image = np.zeros((64, 80, 3), np.uint8)
    image[20:34, 24:40] = (220, 20, 10)
    mask = np.zeros((64, 80), bool)
    mask[20:34, 24:40] = True
    out, out_mask, params = perturb_image_mask(
        image, mask,
        params={"scale": 1, "angle_deg": 0, "tx_frac": 0, "ty_frac": 0,
                "brightness": 1, "contrast": 1, "saturation": 1, "jpeg_quality": 90},
    )
    assert np.array_equal(out_mask, mask)
    assert np.mean(np.abs(out.astype(int) - image.astype(int))) < 8
    moved, moved_mask, _ = perturb_image_mask(
        image, mask,
        params={"scale": 1, "angle_deg": 0, "tx_frac": 0.10, "ty_frac": -0.05,
                "brightness": 1, "contrast": 1, "saturation": 1, "jpeg_quality": 90},
    )
    assert not np.array_equal(moved_mask, mask)
    # The transformed image and mask still overlap in the same colored object.
    assert moved[moved_mask].mean() > 30
    assert params["area_ratio"] == pytest.approx(1.0)


def test_click_is_interior():
    mask = np.zeros((80, 100), bool)
    mask[15:65, 25:75] = True
    x, y, distance = choose_interior_click(mask, np.random.default_rng(2))
    assert mask[y, x]
    assert distance > 0
    # The helper promises at least half the maximum distance transform value.
    import cv2
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    assert distance >= float(dt.max()) * 0.5 - 1e-6


def test_sample_ids_are_deterministic():
    objects = list(range(20))
    assert sample_object_ids(objects, n=8, seed=17) == sample_object_ids(objects, n=8, seed=17)
    assert sample_object_ids(objects, n=8, seed=17) != sample_object_ids(objects, n=8, seed=18)
    assert len(sample_object_ids(objects, n=100, seed=0)) == 20


def test_summarize_records_recall_arithmetic():
    records = [
        {"sample_index": 0, "area_frac": .01, "segmenter": "x", "results": {"gt": {"soft": {"rank": 1, "timing_s": .2}}}},
        {"sample_index": 1, "area_frac": .05, "segmenter": "x", "results": {"gt": {"soft": {"rank": 11, "timing_s": .4}}}},
        {"sample_index": 2, "area_frac": .2, "segmenter": "y", "results": {"gt": {"soft": {"rank": None, "timing_s": .6}}}},
    ]
    for record in records:
        record["level_presets"] = {"soft": {"cost_weight": 0.1}}
        record["appearance_weights"] = {"structure_weight": 0.0, "face_weight": 0.0}
        record["appearance_config"] = {"structure_weight": 0.0, "face_weight": 0.0,
            "pool_keys": 150, "rows_per_key": 3, "face_score_threshold": 0.6,
            "face_missing_score": 0.5, "face_model": None}
    summary = summarize_records(records)
    entry = summary["modes"]["gt"]["soft"]
    assert entry["n"] == 3
    assert entry["recall"] == {"1": pytest.approx(1 / 3), "10": pytest.approx(1 / 3), "50": pytest.approx(2 / 3)}
    assert entry["median_rank_time_s"] == pytest.approx(.4)
    assert summary["failures"] == []


def test_end_to_end_resume_and_shards(tmp_path):
    root = _build(tmp_path / "lib")
    one = tmp_path / "one"
    result = run_selftest(root, one, n=3, seed=4, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1)
    assert result["n"] == 3
    lines = (one / "records.jsonl").read_text().splitlines()
    assert len(lines) == 3
    # Resume must not append duplicate sample records.
    run_selftest(root, one, n=3, seed=4, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1)
    assert len((one / "records.jsonl").read_text().splitlines()) == 3
    shards = tmp_path / "shards"
    run_selftest(root, shards, n=3, seed=4, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1, shard="0/2")
    run_selftest(root, shards, n=3, seed=4, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1, shard="1/2")
    assert len(list(shards.glob("records-*.jsonl"))) == 2
    sh_summary = json.loads((shards / "summary.json").read_text())
    assert sh_summary["n"] == result["n"]
    assert sh_summary["modes"]["gt"]["soft"]["recall"] == result["modes"]["gt"]["soft"]["recall"]


def test_appearance_weights_recorded_and_resume_rejects_mismatch(tmp_path):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    kwargs = dict(n=0, mask_source="gt", modes=("soft",), workers=1)
    summary = run_selftest(root, out, **kwargs)
    assert summary["appearance_weights"] == {"structure_weight": 0.0, "face_weight": 0.0}
    with pytest.raises(ValueError, match="appearance weights"):
        run_selftest(root, out, structure_weight=0.2, **kwargs)


def test_face_weight_without_local_config_is_unavailable_without_crashing(tmp_path, monkeypatch):
    root = _build(tmp_path / "lib")
    monkeypatch.setenv("MCR_CONFIG", str(tmp_path / "missing.toml"))
    summary = run_selftest(root, tmp_path / "out", n=1, mask_source="gt", modes=("exact",),
                           workers=1, face_weight=0.3)
    assert summary["n"] == 1
    assert summary["appearance_weights"]["face_weight"] == 0.3
    assert not summary["failures"]


def test_appearance_config_recorded_and_pool_change_rejected_on_resume_and_merge(tmp_path, monkeypatch):
    root = _build(tmp_path / "lib")
    monkeypatch.setenv("MCR_CONFIG", str(tmp_path / "missing.toml"))
    config = tmp_path / "retrieval.toml"
    config.write_text('[retrieval.appearance]\npool_keys = 1\nface_model = "model-a.onnx"\n')
    kwargs = dict(n=2, mask_source="gt", modes=("exact",), workers=1,
                  retrieval_config=config)
    out = tmp_path / "out"
    summary = run_selftest(root, out, **kwargs)
    expected = {"structure_weight": 0.0, "face_weight": 0.0, "pool_keys": 1,
                "rows_per_key": 3, "face_score_threshold": .6, "face_missing_score": .5,
                "face_model": "model-a.onnx"}
    assert summary["appearance_config"] == expected
    record_path = out / "records.jsonl"
    before = record_path.read_text()
    records = [json.loads(line) for line in before.splitlines()]
    assert all(record["appearance_config"] == expected for record in records)

    config.write_text('[retrieval.appearance]\npool_keys = 2\nface_model = "model-a.onnx"\n')
    with pytest.raises(ValueError, match="appearance configuration"):
        run_selftest(root, out, **kwargs)
    assert record_path.read_text() == before

    records[1]["appearance_config"]["pool_keys"] = 2
    record_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="Cannot merge.*appearance configuration"):
        main(["--out", str(out), "--summarize-only"])


def test_selftest_records_resolved_face_model_even_when_face_weight_zero(tmp_path, monkeypatch):
    root = _build(tmp_path / "lib")
    cache = tmp_path / "cache"
    local = tmp_path / "local.toml"
    local.write_text('[paths]\n' + ''.join(f'{name} = "{tmp_path}"\n' for name in
        ("video_root", "manifest_dir", "annotation_dir", "library_root"))
        + f'hf_cache = "{cache}"\n')
    summary = run_selftest(root, tmp_path / "out", n=0, mask_source="gt", modes=("exact",),
                           workers=1, config_path=local)
    assert summary["appearance_config"]["face_model"] == str(
        cache / "opencv_zoo" / "face_detection_yunet_2023mar.onnx")


def test_sampling_respects_language_filter(tmp_path):
    import pandas as pd
    root = _build(tmp_path / "lib")
    pd.DataFrame([
        {"clip_id": "a", "category": "speech", "lang": "en"},
        {"clip_id": "b", "category": "speech", "lang": "fr"},
    ]).to_csv(root / "clip_language.csv", index=False)
    out = tmp_path / "filtered"
    summary = run_selftest(root, out, n=100, mask_source="gt", modes=("soft",), k_max=5,
                           device="cpu", workers=1, min_subject_score=0, languages="en")
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert records and {row["clip_id"] for row in records} == {"a"}
    assert summary["eligible_pool_size"] == len(records)
    assert summary["languages"] == ["en"] and summary["keep_no_speech"] is False


def test_resume_rejects_changed_language_filter_and_legacy_records(tmp_path):
    import pandas as pd
    root = _build(tmp_path / "lib")
    labels = root / "clip_language.csv"
    pd.DataFrame([
        {"clip_id": "a", "category": "speech", "lang": "en"},
        {"clip_id": "b", "category": "speech", "lang": "fr"},
    ]).to_csv(labels, index=False)
    out = tmp_path / "resume"
    kwargs = dict(n=100, mask_source="gt", modes=("soft",), k_max=5,
                  device="cpu", workers=1, min_subject_score=0)
    run_selftest(root, out, languages="en", **kwargs)
    records_path = out / "records.jsonl"
    before = records_path.read_text()
    with pytest.raises(ValueError, match="Cannot resume"):
        run_selftest(root, out, languages="fr", **kwargs)
    assert records_path.read_text() == before
    records = [json.loads(line) for line in before.splitlines()]
    for record in records:
        for key in ("languages", "keep_no_speech", "language_filter"):
            record.pop(key)
    legacy = "".join(json.dumps(record) + "\n" for record in records)
    records_path.write_text(legacy)
    with pytest.raises(ValueError, match="Cannot resume"):
        run_selftest(root, out, languages="en", **kwargs)
    assert records_path.read_text() == legacy


def test_unavailable_language_filter_warns_with_empty_sample(tmp_path, caplog):
    root = _build(tmp_path / "lib")
    summary = run_selftest(root, tmp_path / "out", n=0, mask_source="gt", modes=("soft",),
                           device="cpu", workers=1, languages="en")
    assert summary["language_filter"].startswith("unavailable")
    assert "language filter unavailable" in caplog.text


@pytest.mark.parametrize("sharded", [False, True])
def test_resume_rejects_changed_pool_with_same_samples_count_and_status(tmp_path, sharded):
    root = _make_root(tmp_path / "lib", clips=("a", "b", "c", "d"), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("mask2former")], FakeEmbedder()).process_clips(["a", "b", "c", "d"])
    consolidate(root)
    labels = root / "clip_language.csv"
    labels.write_text("clip_id,category,lang\na,speech,en\nb,speech,en\nc,speech,en\nd,speech,fr\n")
    # Only the unsampled candidate changes; the previous resume checks all agree.
    assert sample_object_ids(range(4), 2, 1, [0, 1, 2]) == sample_object_ids(range(4), 2, 1, [0, 1, 3]) == [0, 1]
    kwargs = dict(n=2, seed=1, mask_source="gt", modes=("soft",), k_max=5,
                  device="cpu", workers=1, min_subject_score=0, languages="en")
    out = tmp_path / "out"
    first = run_selftest(root, out, shard="0/2" if sharded else None, **kwargs)
    summary_before = (out / "summary.json").read_text()
    records_before = {path.name: path.read_text() for path in out.glob("records*.jsonl")}
    for content in records_before.values():
        assert all(json.loads(line)["eligible_pool_fingerprint"] == first["eligible_pool_fingerprint"]
                   for line in content.splitlines())
    labels.write_text("clip_id,category,lang\na,speech,en\nb,speech,en\nc,speech,fr\nd,speech,en\n")
    with pytest.raises(ValueError, match="Cannot resume.*candidate pool fingerprint"):
        run_selftest(root, out, shard="1/2" if sharded else None, **kwargs)
    assert (out / "summary.json").read_text() == summary_before
    assert {path.name: path.read_text() for path in out.glob("records*.jsonl")} == records_before

    if sharded:
        # Independently produced shards must also be checked by --summarize-only.
        other = tmp_path / "other"
        second = run_selftest(root, other, shard="1/2", **kwargs)
        assert first["eligible_pool_size"] == second["eligible_pool_size"] == 3
        assert first["language_filter"] == second["language_filter"]
        assert first["eligible_pool_fingerprint"] != second["eligible_pool_fingerprint"]
        (out / "records-001-of-002.jsonl").write_text((other / "records-001-of-002.jsonl").read_text())
        with pytest.raises(ValueError, match="Cannot merge.*candidate pool fingerprints"):
            main(["--out", str(out), "--summarize-only"])
        assert (out / "summary.json").read_text() == summary_before


def test_empty_sample_summary_still_guards_candidate_pool(tmp_path):
    root = _build(tmp_path / "lib")
    labels = root / "clip_language.csv"
    labels.write_text("clip_id,category,lang\na,speech,en\nb,speech,fr\n")
    out = tmp_path / "empty"
    kwargs = dict(n=0, mask_source="gt", modes=("soft",), device="cpu", workers=1,
                  min_subject_score=0, languages="en")
    summary = run_selftest(root, out, **kwargs)
    assert summary["eligible_pool_fingerprint"]
    assert not (out / "records.jsonl").read_text()
    assert main(["--out", str(out), "--summarize-only"]) == 0
    assert json.loads((out / "summary.json").read_text())["eligible_pool_fingerprint"] == summary["eligible_pool_fingerprint"]
    assert run_selftest(root, out, **kwargs)["eligible_pool_fingerprint"] == summary["eligible_pool_fingerprint"]
    before = (out / "summary.json").read_text()
    labels.write_text("clip_id,category,lang\na,speech,fr\nb,speech,en\n")
    with pytest.raises(ValueError, match="Cannot resume.*candidate pool fingerprint"):
        run_selftest(root, out, **kwargs)
    assert (out / "summary.json").read_text() == before


def test_pruned_keyframe_changes_selftest_pool_and_rejects_resume_and_merge(tmp_path):
    import pandas as pd

    root = _build(tmp_path / "lib")
    out = tmp_path / "original"
    kwargs = dict(n=100, seed=1, mask_source="gt", modes=("exact",), k_max=5,
                  device="cpu", workers=1, min_subject_score=0, languages=())
    first = run_selftest(root, out, **kwargs)
    records_path = out / "records.jsonl"
    original_records_text = records_path.read_text()
    original_records = [json.loads(line) for line in original_records_text.splitlines()]
    original_summary_text = (out / "summary.json").read_text()

    keyframes_path = root / "keyframes.parquet"
    keyframes = pd.read_parquet(keyframes_path)
    removed_id = keyframes.iloc[0].keyframe_id
    assert any(record["keyframe_id"] == removed_id for record in original_records)
    keyframes.iloc[1:].to_parquet(keyframes_path, index=False)
    with pytest.raises(ValueError, match="Cannot resume.*candidate pool fingerprint"):
        run_selftest(root, out, **kwargs)
    assert records_path.read_text() == original_records_text
    assert (out / "summary.json").read_text() == original_summary_text

    fresh_out = tmp_path / "fresh"
    fresh = run_selftest(root, fresh_out, **kwargs)
    fresh_records = [json.loads(line) for line in (fresh_out / "records.jsonl").read_text().splitlines()]
    objects = pd.read_parquet(root / "objects.parquet")
    expected_ids = set(objects.loc[objects.keyframe_id.isin(keyframes.iloc[1:].keyframe_id), "object_id"])
    assert {record["object_id"] for record in fresh_records} == expected_ids
    assert all(record["keyframe_id"] != removed_id for record in fresh_records)
    assert fresh["eligible_pool_size"] == len(expected_ids) < first["eligible_pool_size"]
    assert fresh["eligible_pool_fingerprint"] != first["eligible_pool_fingerprint"]
    assert all(record["eligible_pool_fingerprint"] == fresh["eligible_pool_fingerprint"]
               for record in fresh_records)
    assert not fresh["failures"]
    with pytest.raises(ValueError, match="Cannot merge.*candidate pool fingerprints"):
        summarize_records(original_records + fresh_records)


def test_merge_rejects_shard_without_pool_fingerprint():
    with pytest.raises(ValueError, match="Cannot merge.*fingerprints"):
        summarize_records([{"eligible_pool_fingerprint": "known", "results": {}}, {"results": {}}])


@pytest.mark.parametrize("bad_summary", ["", '{"n":'])
def test_bad_summary_falls_back_to_shard_records(tmp_path, caplog, bad_summary):
    root = _build(tmp_path / "lib")
    out = tmp_path / "shards"
    kwargs = dict(n=2, seed=4, mask_source="gt", modes=("soft",), k_max=5,
                  device="cpu", workers=1)
    first = run_selftest(root, out, shard="0/2", **kwargs)
    summary_path = out / "summary.json"
    summary_path.write_text(bad_summary)
    caplog.clear()
    second = run_selftest(root, out, shard="1/2", **kwargs)
    assert second["n"] == 2
    assert second["eligible_pool_fingerprint"] == first["eligible_pool_fingerprint"]
    assert "summary" in caplog.text.lower() and "warning" in caplog.text.lower()
    assert not list(out.glob("*.tmp")) and not list(out.glob(".*.tmp"))

    # Even without a readable summary, prior records must validate the pool.
    summary_path.write_text(bad_summary)
    records_path = out / "records-000-of-002.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    records[0]["eligible_pool_fingerprint"] = "different pool"
    records_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="candidate pool fingerprint"):
        run_selftest(root, out, shard="1/2", **kwargs)
    assert summary_path.read_text() == bad_summary


@pytest.mark.parametrize("bad_summary", ["", '{"n":'])
def test_summarize_only_handles_bad_summary_and_checks_records(tmp_path, caplog, bad_summary):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    run_selftest(root, out, n=2, mask_source="gt", modes=("soft",), k_max=5,
                 device="cpu", workers=1)
    summary_path = out / "summary.json"
    summary_path.write_text(bad_summary)
    caplog.clear()
    assert main(["--out", str(out), "--summarize-only"]) == 0
    assert json.loads(summary_path.read_text())["n"] == 2
    assert "summary" in caplog.text.lower() and "warning" in caplog.text.lower()
    assert not list(out.glob("*.tmp")) and not list(out.glob(".*.tmp"))
    summary_path.write_text(bad_summary)
    records_path = out / "records.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    records[0]["eligible_pool_fingerprint"] = "different pool"
    records_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="candidate pool fingerprints"):
        main(["--out", str(out), "--summarize-only"])
    assert summary_path.read_text() == bad_summary


@pytest.mark.parametrize("entrypoint", ["run", "merge"])
@pytest.mark.parametrize("target", ["summary.json", "summary.md"])
def test_summary_replace_failure_preserves_destination_and_cleans_temp(tmp_path, monkeypatch, entrypoint, target):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    kwargs = dict(n=1, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1)
    run_selftest(root, out, **kwargs)
    destination = out / target
    before_text = destination.read_text()
    before_paths = set(out.iterdir())
    real_replace = selftest.os.replace

    def fail_at_target(src, dst):
        if Path(dst) == destination:
            # Before replacement, readers still see the old complete document.
            assert destination.read_text() == before_text
            assert Path(src).parent == out and Path(src).is_file()
            raise OSError("injected replacement failure")
        return real_replace(src, dst)

    monkeypatch.setattr(selftest.os, "replace", fail_at_target)
    with pytest.raises(OSError, match="injected replacement failure"):
        if entrypoint == "run":
            run_selftest(root, out, **kwargs)
        else:
            main(["--out", str(out), "--summarize-only"])
    assert destination.read_text() == before_text
    assert set(out.iterdir()) == before_paths


@pytest.mark.parametrize("target", ["summary.json", "summary.md"])
def test_summary_write_failure_preserves_destination_and_cleans_temp(tmp_path, monkeypatch, target):
    destination = tmp_path / target
    destination.write_text("previous complete summary")
    before_paths = set(tmp_path.iterdir())
    real_tempfile = selftest.tempfile.NamedTemporaryFile

    class FailingWriter:
        def __init__(self, stream):
            self.stream = stream
            self.name = stream.name

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, text):
            self.stream.write(text[:3])
            raise OSError("injected write failure")

    monkeypatch.setattr(selftest.tempfile, "NamedTemporaryFile",
                        lambda *args, **kwargs: FailingWriter(real_tempfile(*args, **kwargs)))
    with pytest.raises(OSError, match="injected write failure"):
        selftest._write_text_atomic(destination, "new complete summary")
    assert destination.read_text() == "previous complete summary"
    assert set(tmp_path.iterdir()) == before_paths


def test_kmax_limits_supported_recall_cutoffs(tmp_path):
    root = _build(tmp_path / "lib")
    out = tmp_path / "k5"
    summary = run_selftest(root, out, n=2, seed=9, mask_source="gt", modes=("soft",), k_max=5, device="cpu", workers=1)
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert records and all(record["k_max"] == 5 for record in records)
    recall = summary["modes"]["gt"]["soft"]["recall"]
    assert recall["1"] is not None and recall["5"] is not None
    assert recall["10"] is None and recall["50"] is None
    markdown = (out / "summary.md").read_text()
    assert "—" in markdown


def test_fake_sam_candidate_selection(tmp_path):
    root = _build(tmp_path / "lib")

    class FakePoint:
        def masks_at_point(self, image, x, y):
            h, w = image.shape[:2]
            good = np.ones((h, w), bool)
            bad = np.zeros((h, w), bool); bad[: max(1, h // 8), : max(1, w // 8)] = True
            return [Detection(bad, .9), Detection(good, .8)]

    out = tmp_path / "sam"
    summary = run_selftest(root, out, n=1, seed=0, mask_source="sam", modes=("soft",), k_max=5, device="cpu", workers=1, point_segmenter=FakePoint())
    rec = json.loads((out / "records.jsonl").read_text().splitlines()[0])
    assert rec["sam"]["best_index"] == 1
    assert rec["sam"]["best_iou"] > rec["sam"]["candidate_0_iou"]
    assert summary["sam"]["n"] == 1


@pytest.mark.parametrize("change", ["missing", "different"])
def test_resume_rejects_existing_records_with_incompatible_level_presets(tmp_path, change):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    kwargs = dict(n=2, seed=4, mask_source="gt", modes=("soft", "hard"),
                  k_max=5, device="cpu", workers=1)
    run_selftest(root, out, **kwargs)
    records_path = out / "records.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    if change == "missing":
        del records[0]["level_presets"]
    else:
        records[0]["level_presets"]["hard"]["cost_weight"] = 0.0
    records_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    before = {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="existing records were produced with different match-level presets; choose a new output directory"):
        run_selftest(root, out, **kwargs)
    assert {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()} == before


@pytest.mark.parametrize("change", ["all_missing", "mixed_missing", "different", "summary_different"])
def test_summarize_only_rejects_incompatible_level_presets(tmp_path, change):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    run_selftest(root, out, n=2, seed=4, mask_source="gt", modes=("soft", "hard"),
                 k_max=5, device="cpu", workers=1)
    records_path = out / "records.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    summary_path = out / "summary.json"
    if change == "all_missing":
        for record in records:
            del record["level_presets"]
    elif change == "mixed_missing":
        del records[0]["level_presets"]
    elif change == "different":
        records[0]["level_presets"]["hard"]["cost_weight"] = 0.0
    else:
        summary = json.loads(summary_path.read_text())
        summary["level_presets"]["hard"]["cost_weight"] = 0.0
        summary_path.write_text(json.dumps(summary))
    records_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    before = {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="match-level presets"):
        main(["--out", str(out), "--summarize-only"])
    assert {path.name: path.read_bytes() for path in out.iterdir() if path.is_file()} == before


def test_resume_rejects_changed_transform_cost_normalisers(tmp_path):
    root = _build(tmp_path / "lib")
    out = tmp_path / "out"
    kwargs = dict(n=2, seed=4, mask_source="gt", modes=("soft", "hard"),
                  k_max=5, device="cpu", workers=1)
    run_selftest(root, out, **kwargs)
    shipped = Path(__file__).resolve().parents[1] / "configs" / "retrieval.toml"
    changed = tmp_path / "retrieval.toml"
    text = shipped.read_text()
    assert "translate_norm = 0.25" in text
    changed.write_text(text.replace("translate_norm = 0.25", "translate_norm = 0.10"))
    with pytest.raises(ValueError, match="match-level presets"):
        run_selftest(root, out, retrieval_config=changed, **kwargs)
