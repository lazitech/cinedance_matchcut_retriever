from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace

from matchcut_retriever.app import _result_gallery_item
from matchcut_retriever.render import render_results, result_panel
from matchcut_retriever.retrieval import Library, QueryObject, rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from test_retrieval import make_library


def test_render_results_writes_grid(tmp_path):
    root = make_library(tmp_path / "library", [("clip", 0, "disc")])
    library = Library.load(root)
    image = np.zeros((80, 120, 3), np.uint8)
    query = QueryObject.from_mask(image, library.mask(0))
    results = rank(library, query, "soft", params=RetrievalConfig(workers=1), k=1)
    output = tmp_path / "grid.jpg"
    render_results(image, query.mask, results, library, output)
    assert output.is_file()
    rendered = Image.open(output)
    assert rendered.width >= 900 and rendered.height >= 300


@pytest.mark.parametrize("damage", ["deleted", "unreadable"])
def test_render_missing_keyframe_uses_grey_placeholder_and_keeps_caption(tmp_path, damage):
    root = make_library(tmp_path / "library", [("clip", 0, "disc")])
    library = Library.load(root)
    image = np.zeros((80, 120, 3), np.uint8)
    query = QueryObject.from_mask(image, library.mask(0))
    config = RetrievalConfig(workers=1, structure_weight=0, face_weight=0)
    results = rank(library, query, "exact", params=config, k=1)
    path = library.keyframe_path(results[0].keyframe_id)
    if damage == "deleted":
        path.unlink()
    else:
        path.write_bytes(b"not a valid image")

    # The resized candidate panel has grey pixels at the top-left of its
    # image area; its object outline and the overlay are still drawn.
    panel = result_panel(library, image, query.mask, results[0])
    assert panel.shape == (440, 320, 3)
    np.testing.assert_array_equal(panel[10, 10], [128, 128, 128])
    gallery, caption = _result_gallery_item(SimpleNamespace(library=library), image, query.mask, results[0], 1)
    np.testing.assert_array_equal(gallery, panel)
    assert "#1 clip" in caption and "score=" in caption

    output = tmp_path / "grid.png"
    render_results(image, query.mask, results, library, output)
    grid = np.asarray(Image.open(output).convert("RGB"))
    np.testing.assert_array_equal(grid[40, 330], [128, 128, 128])
    # The regular caption remains present below the candidate panel.
    assert np.any(grid[260:320, 328:640] > 25)
