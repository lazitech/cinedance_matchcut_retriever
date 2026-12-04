"""Appearance controls are forwarded by both frontends."""
from dataclasses import replace

import numpy as np
import pytest

import matchcut_retriever.app as app_module
from matchcut_retriever.config import Paths
from matchcut_retriever.query import build_parser, resolve_face_model
from matchcut_retriever.retrieval import RankedResults
from matchcut_retriever.retrieval_config import RetrievalConfig
from test_app import _engine


def test_query_flags_and_face_model_resolution(tmp_path):
    args = build_parser().parse_args([
        "--image", "image.png", "--x", "1", "--y", "2", "--out", str(tmp_path),
        "--structure-weight", "0.15", "--face-weight", "0.75",
    ])
    assert (args.structure_weight, args.face_weight) == (0.15, 0.75)
    paths = Paths(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path / "cache")
    cfg = resolve_face_model(RetrievalConfig(), paths)
    assert cfg.face_model == str(paths.hf_cache / "opencv_zoo" / "face_detection_yunet_2023mar.onnx")
    assert resolve_face_model(replace(cfg, face_model="custom.onnx"), paths).face_model == "custom.onnx"


def test_app_sliders_forward_weights_and_show_status(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    engine = _engine(tmp_path)
    seen = []

    def fake_rank(_library, _query, _mode, **kwargs):
        seen.append(kwargs["params"])
        results = RankedResults()
        results.appearance = "structure 0.15; face 0.75"
        return results

    monkeypatch.setattr(app_module, "rank", fake_rank)
    app = app_module.build_app(engine)
    sliders = {getattr(c, "label", None): c for c in app.blocks.values()
               if c.__class__.__name__ == "Slider"}
    # The structure term stays configurable (TOML / CLI) but has no slider in the UI.
    assert "Interior structure weight" not in sliders
    assert sliders["Face orientation weight"].value == engine.config.face_weight
    handler = next(dep.fn for dep in app.fns.values()
                   if dep.fn is not None and dep.fn.__name__ == "do_search")
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=bool)
    mask[40:56, 50:70] = True
    state = {"prepared": image, "items": [{"mask": mask}]}
    result = handler("0: item", state, "exact", 0, 0, 5, 1, 1, 0, 0, True, 0.75)
    assert (seen[-1].structure_weight, seen[-1].face_weight) == (engine.config.structure_weight, 0.75)
    assert "Appearance: structure 0.15; face 0.75" in result[1]


def test_query_cli_saves_weights_status_and_scores(tmp_path, monkeypatch):
    import json
    from PIL import Image
    import matchcut_retriever.query as query_module

    image = np.full((40, 40, 3), 120, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    image_path, mask_path = tmp_path / "image.png", tmp_path / "mask.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    seen = []

    class Row:
        def to_dict(self):
            return {"structure_sim": 0.8, "face_term": 0.5,
                    "query_face_yaw": 0.2, "candidate_face_yaw": None}

    def fake_rank(_library, _query, _mode, **kwargs):
        seen.append(kwargs["params"])
        results = RankedResults([Row()])
        results.appearance = "structure 0.15; face: no face in query subject"
        return results

    monkeypatch.setattr(query_module.Library, "load", lambda *args, **kwargs: object())
    monkeypatch.setattr(query_module, "rank", fake_rank)
    monkeypatch.setattr(query_module, "render_results", lambda *args: None)
    out = tmp_path / "out"
    query_module.main(["--image", str(image_path), "--x", "20", "--y", "20",
                       "--prepared", "--mask", str(mask_path), "--no-clip",
                       "--library-root", str(tmp_path), "--out", str(out),
                       "--structure-weight", "0.15", "--face-weight", "0.75"])
    payload = json.loads((out / "results.json").read_text())
    assert (seen[0].structure_weight, seen[0].face_weight) == (0.15, 0.75)
    assert payload["appearance"] == "structure 0.15; face: no face in query subject"
    assert payload["results"][0]["structure_sim"] == 0.8
    assert payload["results"][0]["candidate_face_yaw"] is None
