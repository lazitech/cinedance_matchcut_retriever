"""CPU-only checks for the Gradio query engine."""

import numpy as np
import cv2
import pandas as pd
from pathlib import Path

from matchcut_retriever.app import QueryEngine
import matchcut_retriever.app as app_module
from matchcut_retriever.models import Detection
from matchcut_retriever.library import LibraryBuilder, consolidate
from matchcut_retriever.config import Paths
from matchcut_retriever.app import build_app

from test_library import FakeEmbedder, FakeSegmenter, _make_root


class FakeSam:
    def __init__(self):
        self.calls = []

    def masks_at_point(self, image, x, y):
        self.calls.append((image.shape, float(x), float(y)))
        mask = np.zeros(image.shape[:2], dtype=bool)
        yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
        mask[(xx - int(round(x))) ** 2 + (yy - int(round(y))) ** 2 < 20**2] = True
        return [Detection(mask, 0.9, None, "fake-sam")]


class CountingClip(FakeEmbedder):
    def __init__(self):
        self.calls = 0

    def embed_masked(self, images, masks):
        self.calls += 1
        return super().embed_masked(images, masks)


def _engine(tmp_path, clip=None):
    root = _make_root(tmp_path, clips=("a", "b"), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("sam2_auto")], FakeEmbedder()).process_clips(["a", "b"])
    consolidate(root)
    return QueryEngine(library_root=root, sam=FakeSam(), clip=clip or CountingClip())


def test_candidates_maps_click_after_black_bar_crop(tmp_path):
    engine = _engine(tmp_path)
    image = np.full((200, 400, 3), 120, dtype=np.uint8)
    image[:40] = 0
    image[160:] = 0
    prepared, candidates = engine.candidates(image, 200, 100)
    assert prepared.shape[1] == 640
    assert len(candidates) == 1
    # Active region is 400x120, so the click maps to (320, 96).
    _, x, y = engine.sam.calls[-1]
    assert abs(x - 320) < 2 and abs(y - 96) < 2
    assert candidates[0]["mask"].shape == prepared.shape[:2]


def test_search_merges_per_shot_and_caches_semantic_query(tmp_path):
    clip = CountingClip()
    engine = _engine(tmp_path, clip=clip)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:56, 50:70] = True
    results, _, warnings = engine.search(image, mask, mode="soft", semantic=0.5, k=5)
    assert results
    assert len({(r.clip_id, r.shot_no) for r in results}) == len(results)
    assert warnings == []
    engine.search(image, mask, mode="soft", semantic=0.5, k=5)
    assert clip.calls == 1


def test_clip_cache_key_includes_shape_and_dtype(tmp_path):
    clip = CountingClip()
    engine = _engine(tmp_path, clip=clip)
    image = np.full((8, 12, 3), 128, dtype=np.uint8)
    mask = np.zeros((8, 12), dtype=bool)
    mask[2:6, 3:8] = True
    engine._clip_vector(image, mask)
    # Same bytes with a different image shape must not reuse the first entry.
    image_reshaped = image.reshape(4, 24, 3)
    mask_reshaped = mask.reshape(4, 24)
    engine._clip_vector(image_reshaped, mask_reshaped)
    assert clip.calls == 2


def test_library_root_override_still_loads_machine_paths(tmp_path, monkeypatch):
    root = _make_root(tmp_path, clips=("a",), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("sam2_auto")], FakeEmbedder()).process_clips(["a"])
    consolidate(root)
    expected = Paths(tmp_path / "videos", tmp_path, tmp_path, root, tmp_path / "hf")
    monkeypatch.setattr("matchcut_retriever.app.load_paths", lambda config=None: expected)
    engine = QueryEngine(library_root=root, sam=FakeSam(), clip=CountingClip())
    assert engine.paths == expected
    assert engine.last_message is None


def test_search_reports_tiny_mask_warning(tmp_path):
    engine = _engine(tmp_path)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:42, 50:52] = True
    _, _, warnings = engine.search(image, mask, mode="hard", semantic=0.0, k=3)
    assert any("outside the library" in warning or "hard scale limits" in warning for warning in warnings)


def test_shot_video_is_cached_and_missing_source_is_reported(tmp_path):
    root = _make_root(tmp_path, clips=("a",), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("sam2_auto")], FakeEmbedder()).process_clips(["a"])
    consolidate(root)
    pd.DataFrame([{"clip_id": "a", "shot_no": 1, "start_s": 0.2, "end_s": 0.8}]).to_parquet(root / "shots.parquet", index=False)
    video_root = tmp_path / "videos"
    video_root.mkdir()
    writer = cv2.VideoWriter(str(video_root / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    for value in range(20):
        writer.write(np.full((120, 80, 3), value * 8, dtype=np.uint8))
    writer.release()
    paths = Paths(video_root, tmp_path, tmp_path, root, tmp_path)
    engine = QueryEngine(library_root=root, paths=paths, sam=FakeSam(), clip=CountingClip())
    first = engine.shot_video("a", 1)
    assert first is not None and Path(first).is_file()
    second = engine.shot_video("a", 1)
    assert second == first
    capture = cv2.VideoCapture(first)
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) <= 640
    assert 0.3 <= capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS) <= 1.1
    capture.release()
    assert engine.shot_video("missing", 1) is None
    assert "source video is missing" in (engine.last_message or "")


def test_build_app_with_injected_engine_does_not_launch(tmp_path):
    import pytest

    pytest.importorskip("gradio")  # optional `app` extra
    engine = _engine(tmp_path)
    app = build_app(engine)
    assert app is not None
    # Shot clips live under the library, so launch() must allow that directory.
    assert str(engine.video_cache_dir) in app.matchcut_allowed_paths
    assert str(engine.clip_link_dir) in app.matchcut_allowed_paths


def test_language_checkbox_reaches_rank(tmp_path, monkeypatch):
    import pytest
    from dataclasses import replace
    from matchcut_retriever.retrieval import RankedResults

    pytest.importorskip("gradio")
    engine = _engine(tmp_path)
    received = []
    def fake_rank(*args, **kwargs):
        received.append(kwargs["params"].languages)
        return RankedResults()
    monkeypatch.setattr(app_module, "rank", fake_rank)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool); mask[40:56, 50:70] = True
    state = {"prepared": image, "items": [{"mask": mask}]}
    for languages, label in [(("en",), "English-language clips only"),
                             (("fr", "de"), "Only clips in: fr, de"),
                             ((), "English-language clips only")]:
        engine.config = replace(engine.config, languages=languages)
        app = build_app(engine)
        checkbox = next(component for component in app.blocks.values()
                        if component.__class__.__name__ == "Checkbox" and component.label == label)
        assert checkbox.value is bool(languages)
        handler = next(dep.fn for dep in app.fns.values() if dep.fn is not None and dep.fn.__name__ == "do_search")
        for value in (True, False):
            handler("0: item", state, "soft", 0.0, 0.0, 5, 0.8, 1.25, 0.1, 6.0, value)
    assert received == [("en",), (), ("fr", "de"), (), ("en",), ()]


def test_mode_changes_update_limits_and_search_passes_overrides(tmp_path, monkeypatch):
    import pytest
    from matchcut_retriever.retrieval import RankedResults

    pytest.importorskip("gradio")
    engine = _engine(tmp_path)
    received = []
    def fake_rank(_library, _query, mode, **kwargs):
        received.append((mode, kwargs["params"]))
        return RankedResults()
    monkeypatch.setattr(app_module, "rank", fake_rank)
    app = build_app(engine)
    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn is not None}
    change = handlers["on_mode_change"]
    for mode, expected, interactive in (
        ("medium", (0.8, 1.25, 0.1, 6), True),
        ("hard", (0.9, 1.11, 0.05, 3), True),
        ("exact", (1, 1, 0, 0), False),
        ("soft", (0.8, 1.25, 0.1, 6), False),
    ):
        updates = change(mode)
        assert tuple(update["value"] for update in updates) == expected
        assert all(update["interactive"] is interactive for update in updates)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool); mask[40:56, 50:70] = True
    state = {"prepared": image, "items": [{"mask": mask}]}
    for selected in ("medium", "hard"):
        handlers["do_search"]("0: item", state, selected, 0.0, 0.0, 5, 0.92, 1.08, 0.04, 2.0, True)
        mode, params = received[-1]
        assert mode == selected
        limits = params.limits_for(mode)
        assert (limits.min_scale, limits.max_scale, limits.max_translate_frac, limits.max_rot_deg) == (0.92, 1.08, 0.04, 2.0)
    # Disabled slider values must not alter existing explicit configuration.
    from matchcut_retriever.retrieval_config import override_config
    engine.config = override_config(engine.config, min_scale=0.7, max_rot_deg=9)
    for selected in ("soft", "exact"):
        handlers["do_search"]("0: item", state, selected, 0.0, 0.0, 5, 0.92, 1.08, 0.04, 2.0, True)
        mode, params = received[-1]
        assert mode == selected
        assert params._hard_limit_overrides == engine.config._hard_limit_overrides
        assert params.limits_for(mode) == engine.config.limits_for(mode)
    with pytest.raises(ValueError, match="soft, medium, hard, exact"):
        engine.search(image, mask, mode="invalid")


def test_slider_ranges_include_configured_presets(tmp_path):
    import pytest
    from dataclasses import replace

    pytest.importorskip("gradio")
    engine = _engine(tmp_path)
    levels = dict(engine.config.levels)
    levels["hard"] = replace(levels["hard"], min_scale=0.05, max_scale=2.5,
                             max_translate_frac=1.5, max_rot_deg=200.0)
    engine.config = replace(engine.config, levels=levels)
    app = build_app(engine)
    sliders = {component.label: component for component in app.blocks.values()
               if component.__class__.__name__ == "Slider"}
    for label, value in (("Minimum scale", 0.05), ("Maximum scale", 2.5),
                         ("Max translate (frame width fraction)", 1.5),
                         ("Max rotation (degrees)", 200.0)):
        assert sliders[label].minimum <= value <= sliders[label].maximum
    change = next(dep.fn for dep in app.fns.values() if dep.fn is not None and dep.fn.__name__ == "on_mode_change")
    assert tuple(update["value"] for update in change("hard")) == (0.05, 2.5, 1.5, 200.0)


def test_main_configures_and_launches_app(monkeypatch, tmp_path):
    calls = {}
    # main() points Gradio's temp dir at the library; setenv lets monkeypatch restore it.
    monkeypatch.setenv("GRADIO_TEMP_DIR", "")
    library = str(tmp_path / "library")

    class FakeEngine:
        def warm_up(self):
            calls["warm_up"] = calls.get("warm_up", 0) + 1

    class FakeApp:
        matchcut_allowed_paths = ["/tmp/library/cache/shot_clips"]
        matchcut_engine = FakeEngine()

        def queue(self):
            calls["queued"] = True
            return self

        def launch(self, **kwargs):
            calls["launch"] = kwargs

    def fake_build_app(**kwargs):
        calls["build"] = kwargs
        return FakeApp()

    monkeypatch.setattr(app_module, "build_app", fake_build_app)
    assert app_module.main(["--library-root", library, "--host", "0.0.0.0", "--port", "8123", "--share"]) == 0
    assert calls["build"]["library_root"] == library
    assert app_module.os.environ["GRADIO_TEMP_DIR"] == str(tmp_path / "library" / "cache" / "gradio")
    assert (tmp_path / "library" / "cache" / "gradio").is_dir()
    assert calls["queued"] is True
    assert calls["launch"] == {"server_name": "0.0.0.0", "server_port": 8123, "share": True,
                               "allowed_paths": ["/tmp/library/cache/shot_clips"]}
    # Models are loaded before serving so the first click does not pay the cold start.
    assert calls["warm_up"] == 1
    assert app_module.main(["--library-root", library, "--no-warmup"]) == 0
    assert calls["warm_up"] == 1


def test_warm_up_loads_sam_and_clip(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._sam = engine._clip = None
    loaded = []
    import matchcut_retriever.models as models
    monkeypatch.setattr(models, "SamPointSegmenter", lambda **kw: loaded.append("sam") or "sam")
    monkeypatch.setattr(models, "ClipEmbedder", lambda **kw: loaded.append("clip") or "clip")
    engine.warm_up()
    assert loaded == ["sam", "clip"]


def test_gradio_temp_dir_defaults_to_per_user_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(app_module.tempfile, "gettempdir", lambda: str(tmp_path))
    path = Path(app_module._ensure_gradio_temp_dir())
    assert path.parent == tmp_path and path.name.startswith("gradio-") and path.is_dir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", "/custom/dir")
    assert app_module._ensure_gradio_temp_dir() == "/custom/dir"


def test_select_handlers_receive_gradio_event_data(tmp_path):
    import pytest

    gr = pytest.importorskip("gradio")
    from gradio.helpers import special_args

    app = build_app(_engine(tmp_path))
    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn is not None}
    event = gr.SelectData(None, {"index": [12, 34], "value": None})
    for name, inputs in (("on_select", [None]), ("on_result", [[]])):
        args, *_ = special_args(handlers[name], inputs, None, event)
        assert isinstance(args[-1], gr.SelectData), name
        assert list(args[-1].index) == [12, 34]


def test_gallery_panel_stacks_candidate_over_overlay(tmp_path):
    engine = _engine(tmp_path)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:56, 50:70] = True
    results, _, _ = engine.search(image, mask, mode="soft", semantic=0.0, k=5)
    panel, caption = app_module._result_gallery_item(engine, image, mask, results[0], 1)
    assert panel.shape == (440, 320, 3)
    assert caption.startswith("#1 ")


def _clip_engine(tmp_path, keyframe_rows=None):
    root = _make_root(tmp_path, clips=("a",), frames_per_clip=1)
    LibraryBuilder(root, [FakeSegmenter("sam2_auto")], FakeEmbedder()).process_clips(["a"])
    consolidate(root)
    pd.DataFrame([{"clip_id": "a", "shot_no": 1, "start_s": 0.2, "end_s": 1.8}]).to_parquet(root / "shots.parquet", index=False)
    if keyframe_rows is not None:
        keyframes = pd.read_parquet(root / "keyframes.parquet")
        keyframe_rows(keyframes).to_parquet(root / "keyframes.parquet", index=False)
    video_root = tmp_path / "videos"
    video_root.mkdir()
    writer = cv2.VideoWriter(str(video_root / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 120))
    for value in range(20):
        writer.write(np.full((120, 80, 3), value * 8, dtype=np.uint8))
    writer.release()
    paths = Paths(video_root, tmp_path, tmp_path, root, tmp_path)
    return QueryEngine(library_root=root, paths=paths, sam=FakeSam(), clip=CountingClip()), video_root


def test_clip_video_links_full_source_named_with_hit_frame(tmp_path):
    def set_frame(df):
        df.loc[df.keyframe_id == "a:1:0", "frame_idx"] = 13
        return df

    engine, video_root = _clip_engine(tmp_path, set_frame)
    path, frame_idx = engine.clip_video("a", "a:1:0", 1.3)
    assert frame_idx == 13
    link = Path(path)
    assert link.name == "a_frame13.mp4" and link.is_symlink()
    assert link.resolve() == (video_root / "a.mp4").resolve()
    # Re-requesting reuses the same link; the full, unmodified clip is served.
    assert engine.clip_video("a", "a:1:0", 1.3) == (path, 13)
    assert link.read_bytes() == (video_root / "a.mp4").read_bytes()
    allowed = engine.allowed_paths()
    assert str(video_root) in allowed and str(engine.clip_link_dir) in allowed

    missing_path, _ = engine.clip_video("missing", None, 0.5)
    assert missing_path is None and "source video is missing" in (engine.last_message or "")


def test_allowed_paths_include_only_resolved_video_file_link_parents(tmp_path):
    engine, video_root = _clip_engine(tmp_path)
    source_a, source_b, other = (tmp_path / name for name in ("source_a", "source_b", "other"))
    for directory in (source_a, source_b, other):
        directory.mkdir()
    for source in (source_a / "first.mp4", source_a / "duplicate.mp4", source_b / "second.mp4"):
        source.write_bytes(b"video")
        (video_root / source.name).symlink_to(source)
    (other / "notes.txt").write_text("not a video")
    (video_root / "notes.txt").symlink_to(other / "notes.txt")
    (video_root / "directory.mp4").symlink_to(other, target_is_directory=True)
    (video_root / "missing.mp4").symlink_to(other / "missing.mp4")

    allowed = engine.allowed_paths()
    assert allowed.count(str(source_a.resolve())) == 1
    assert allowed.count(str(source_b.resolve())) == 1
    assert str(other.resolve()) not in allowed
    for name in ("first.mp4", "second.mp4"):
        assert str((video_root / name).resolve().parent) in allowed


def test_hit_frame_falls_back_to_actual_fps(tmp_path):
    def drop_frame(df):
        df = df.drop(columns=["frame_idx"])
        df.loc[df.keyframe_id == "a:1:0", "t_s"] = 1.2
        return df

    engine, _ = _clip_engine(tmp_path, drop_frame)
    assert engine.hit_frame("a", "a:1:0", 1.2) == 12  # 10 fps video
    path, frame_idx = engine.clip_video("a", "a:1:0", 1.2)
    assert frame_idx == 12 and Path(path).name == "a_frame12.mp4"


def test_on_result_shows_full_clip_then_builds_bundle(tmp_path):
    import pytest
    import zipfile

    gr = pytest.importorskip("gradio")
    from gradio.helpers import special_args

    engine, video_root = _clip_engine(tmp_path)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:56, 50:70] = True
    results, _, _ = engine.search(image, mask, mode="soft", semantic=0.0, k=5)
    assert results
    app = build_app(engine)
    assert str(engine.clip_link_dir) in app.matchcut_allowed_paths
    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn is not None}
    event = gr.SelectData(None, {"index": 0, "value": None})
    args, *_ = special_args(handlers["on_result"], [list(results)], None, event)
    breakdown, info, path, button, selected, status = handlers["on_result"](*args)
    expected = engine.hit_frame(results[0].clip_id, results[0].keyframe_id, results[0].t_s)
    assert breakdown["hit_frame_idx"] == expected
    assert Path(path).name == f"{results[0].clip_id}_frame{expected}.mp4"
    assert f"hit frame {expected}" in info and "error" not in breakdown
    # The video shows first; the bundle button stays disabled until the chained step runs.
    assert button["interactive"] is False and selected["frame_idx"] == expected
    query = {"mask": mask, "transform": None, "orig_shape": None, "original": image, "params": {"mode": "soft"}}
    button, bundle, note = handlers["make_bundle"](selected, query, None)
    assert button["interactive"] is True and button["value"] == bundle and "Bundle ready" in note
    assert Path(bundle).name == f"matchcut_{results[0].clip_id}_frame{expected}.zip"
    assert str(engine.bundle_dir) in app.matchcut_allowed_paths
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        stem = f"{results[0].clip_id}_frame{expected}"
        assert names == {f"{stem}.mp4", f"{stem}_mask.png", "query_mask_100x80.png", "query_image.png", "match.json"}
        assert archive.read(f"{stem}.mp4") == (video_root / f"{results[0].clip_id}.mp4").read_bytes()
    # Selecting another result discards the previous bundle.
    _, second, _ = handlers["make_bundle"](selected, None, bundle)
    assert not Path(bundle).exists() and Path(second).exists()
    assert handlers["make_bundle"](None, None, second)[0]["interactive"] is False and not Path(second).exists()


def _read_png(archive, name):
    return cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_UNCHANGED)


def test_bundle_masks_and_video_to_query_affine(tmp_path):
    import json
    import zipfile
    from matchcut_retriever.framing import prepare_image

    engine, _ = _clip_engine(tmp_path)
    object_id = 0
    library_mask = np.asarray(engine.library.mask(object_id), dtype=bool)
    row = engine.library.objects.iloc[object_id]
    # Query = the library object itself, on an upload with 20-px black bars added.
    kh, kw = library_mask.shape
    keyframe = np.full((kh, kw, 3), 128, dtype=np.uint8)
    upload = np.zeros((kh + 40, kw, 3), dtype=np.uint8)
    upload[20:20 + kh] = keyframe
    prepared, transform = prepare_image(upload, long_side=640)
    query_mask = app_module.resize_mask(library_mask, prepared.shape[:2])
    results, _, _ = engine.search(prepared, query_mask, mode="exact", semantic=0.0, k=5)
    hit = next(r for r in results if r.object_id == object_id)
    query = {"mask": query_mask, "transform": transform, "orig_shape": upload.shape[:2], "original": upload,
             "params": {"mode": "exact"}}
    bundle = engine.match_bundle(hit, 13, query)
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("match.json"))
        result_mask = _read_png(archive, f"{row.clip_id}_frame13_mask.png")
        query_png = _read_png(archive, f"query_mask_{kw}x{kh + 40}.png")
        query_image = cv2.cvtColor(_read_png(archive, "query_image.png"), cv2.COLOR_BGR2RGB)
    # Result mask at source-video size (the synthetic video is 80x120), binary.
    assert result_mask.shape == (120, 80) and set(np.unique(result_mask)) <= {0, 255}
    assert ((result_mask > 0) == app_module.resize_mask(library_mask, (120, 80))).all()
    # Query mask and image at upload size; the cropped bars stay empty.
    assert query_png.shape == upload.shape[:2] and not query_png[:20].any() and not query_png[-20:].any()
    assert (query_image == upload).all()
    assert manifest["hit_frame_idx"] == 13 and manifest["video"]["width"] == 80
    assert manifest["search"] == {"mode": "exact"} and manifest["result"]["object_id"] == object_id
    # Warping the video-resolution result mask with the affine lands on the query mask.
    affine = np.array(manifest["video_to_query_affine"])
    warped = cv2.warpAffine((result_mask > 0).astype(np.uint8), affine, (upload.shape[1], upload.shape[0]),
                            flags=cv2.INTER_NEAREST) > 0
    truth = query_png > 0
    assert (warped & truth).sum() / (warped | truth).sum() > 0.9
    # Without a source video the bundle still has the mask at keyframe resolution.
    engine.paths = None
    with zipfile.ZipFile(engine.match_bundle(hit, None)) as archive:
        names = archive.namelist()
        assert f"{row.clip_id}_object{object_id}_mask.png" in names and not any(n.endswith(".mp4") for n in names)
        assert _read_png(archive, f"{row.clip_id}_object{object_id}_mask.png").shape == library_mask.shape
        assert json.loads(archive.read("match.json"))["video"]["missing"] is True


def test_search_snapshots_query_for_bundle(tmp_path):
    import pytest

    gr = pytest.importorskip("gradio")
    from gradio.helpers import special_args

    engine = _engine(tmp_path)
    app = build_app(engine)
    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values() if dep.fn is not None}
    image = np.full((90, 160, 3), 128, dtype=np.uint8)
    event = gr.SelectData(None, {"index": [80, 45], "value": None})
    args, *_ = special_args(handlers["on_select"], [image], None, event)
    preview, radio, message, st = handlers["on_select"](*args)
    assert st["original"] is image and st["orig_shape"] == (90, 160)
    preview2, st2 = handlers["on_candidate"](radio["value"], st)
    assert st2 is st
    empty = handlers["do_search"](None, st, "soft", 0.0, 0.5, 5, 0.8, 1.25, 0.1, 6.0)
    assert len(empty) == 7 and empty[4]["interactive"] is False and empty[5] is None
    searched = handlers["do_search"](radio["value"], st, "medium", 0.0, 0.0, 5, 0.8, 1.25, 0.1, 6.0)
    assert len(searched) == 7 and searched[4]["interactive"] is False and searched[6] == ""
    query = searched[5]
    assert query["original"] is image and query["mask"] is st["items"][0]["mask"]
    assert query["params"]["mode"] == "medium" and query["params"]["limits"]["max_rot_deg"] == 6.0


def test_mask_to_original_undoes_crop_and_resize():
    from matchcut_retriever.framing import prepare_image

    image = np.zeros((140, 200, 3), dtype=np.uint8)
    image[20:120] = 128  # 20-px black bars above and below
    truth = np.zeros((140, 200), dtype=bool)
    truth[50:90, 60:140] = True
    prepared, transform = prepare_image(image, long_side=640)
    assert transform.crop == (0, 20, 200, 120)
    small = app_module.resize_mask(truth[20:120], prepared.shape[:2])
    back = app_module.mask_to_original(small, transform, image.shape[:2])
    assert back.shape == (140, 200)
    assert not back[:20].any() and not back[120:].any()
    iou = (back & truth).sum() / (back | truth).sum()
    assert iou > 0.95



def test_default_mode_is_exact_and_preselected(tmp_path, monkeypatch):
    import gradio as gr
    import pytest
    from matchcut_retriever.retrieval import RankedResults
    from matchcut_retriever.retrieval_config import load_retrieval_config, override_config, RetrievalConfig

    assert load_retrieval_config().default_mode == "exact"
    assert RetrievalConfig().default_mode == "exact"
    with pytest.raises(ValueError, match="default_mode"):
        RetrievalConfig(default_mode="loose")
    engine = _engine(tmp_path)
    received = []
    monkeypatch.setattr(app_module, "rank", lambda _lib, _q, mode, **kw: received.append(mode) or RankedResults())
    app = build_app(engine)
    radio = next(block for block in app.blocks.values() if isinstance(block, gr.Radio) and block.label == "Mode")
    assert radio.value == "exact"
    sliders = [block for block in app.blocks.values() if isinstance(block, gr.Slider)
               and block.label in {"Minimum scale", "Maximum scale", "Max translate (frame width fraction)", "Max rotation (degrees)"}]
    assert sorted(s.value for s in sliders) == [0.0, 0.0, 1.0, 1.0]
    assert all(s.interactive is False for s in sliders)
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool); mask[40:56, 50:70] = True
    engine.search(image, mask, semantic=0.0, k=5)
    assert received[-1] == "exact"
    # A config preselecting medium unlocks the sliders with medium's preset.
    from dataclasses import replace
    engine.config = replace(engine.config, default_mode="medium")
    app = build_app(engine)
    sliders = [block for block in app.blocks.values() if isinstance(block, gr.Slider) and block.label == "Maximum scale"]
    assert sliders[0].value == 1.25 and sliders[0].interactive is True


def test_expired_upload_reports_a_clear_error(tmp_path):
    import gradio as gr
    import pytest
    from gradio.data_classes import FileData

    component = app_module._query_image_component(gr, label="Query image", type="numpy")
    assert type(component) is gr.Image
    missing = FileData(path=str(tmp_path / "gone.png"), orig_name="gone.png")
    with pytest.raises(gr.Error, match="upload it again"):
        component.preprocess(gr.components.image.ImageData(**missing.model_dump()))


def test_prune_cached_videos_keeps_uploads_and_recent_clips(tmp_path):
    import os, time
    old, new, upload = tmp_path / "a" / "x.mp4", tmp_path / "b" / "y.mp4", tmp_path / "c" / "q.png"
    for path in (old, new, upload):
        path.parent.mkdir(); path.write_bytes(b"0")
    stale = time.time() - app_module.VIDEO_CACHE_MAX_AGE_S - 60
    os.utime(old, (stale, stale)); os.utime(upload, (stale, stale))
    assert app_module.prune_cached_videos(tmp_path) == 1
    assert not old.exists() and not old.parent.exists()
    assert new.exists() and upload.exists()
    assert app_module.prune_cached_videos(None) == 0
    assert app_module.GRADIO_CACHE_MAX_AGE_S == 24 * 3600
