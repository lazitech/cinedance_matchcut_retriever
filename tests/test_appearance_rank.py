"""Synthetic integration checks for the final appearance rerank."""
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image

from matchcut_retriever import retrieval
from matchcut_retriever.retrieval import Library, QueryObject, rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from matchcut_retriever.shape import soft_match
from test_retrieval import make_library


def _config(**kwargs):
    return RetrievalConfig(workers=1, structure_weight=0, face_weight=0,
                           min_subject_score=0, languages=(), **kwargs)


def test_zero_weights_preserve_geometric_semantic_ranking_without_images(tmp_path, monkeypatch):
    root = make_library(tmp_path / 'zero', [
        ('disc', 0, 'disc'), ('square', 0, 'square'),
        ('disc2', 0, 'disc', (80, 120), (64, 40), 12),
    ])
    lib = Library.load(root)
    q = QueryObject.from_mask(np.zeros((80, 120, 3), np.uint8), lib.mask(0), [1, 0])
    monkeypatch.setattr(lib, 'keyframe_path', lambda _: pytest.fail('loaded keyframe'))
    weight = 0.25
    cfg = _config()
    got = rank(lib, q, 'soft', semantic_weight=weight, params=cfg, k=10)
    expected = []
    for oid, row in lib.objects.iterrows():
        match = soft_match(q.mask, lib.mask(oid), cfg.soft_params)
        score = match.score + weight * float(q.clip_vector @ lib.clip_emb[oid].astype(np.float32))
        expected.append((int(oid), float(score), float(match.score)))
    expected.sort(key=lambda value: (-value[1], -value[2], value[0]))
    assert [r.object_id for r in got] == [value[0] for value in expected]
    assert [r.final_score for r in got] == pytest.approx([value[1] for value in expected])
    assert got.appearance == 'off'
    assert all(r.structure_sim is None and r.face_term is None for r in got)


def _pattern():
    image = np.full((80, 120, 3), 30, np.uint8)
    cv2.rectangle(image, (48, 31), (52, 48), (220, 220, 220), -1)
    cv2.line(image, (52, 33), (59, 33), (220, 220, 220), 2)
    return image


def test_matching_interior_beats_better_iou_mirror(tmp_path):
    root = make_library(tmp_path / 'interior', [
        ('mirror', 0, 'square'),
        ('matching', 0, 'square', (80, 120), (61, 40), 12),
    ])
    image = _pattern()
    Image.fromarray(np.ascontiguousarray(image[:, ::-1])).save(root / 'keyframe_0.jpg', quality=100)
    Image.fromarray(image).save(root / 'keyframe_1.jpg', quality=100)
    lib = Library.load(root)
    query = QueryObject.from_mask(image, lib.mask(0))
    results = rank(lib, query, 'exact', params=replace(_config(), structure_weight=0.8), k=10)
    assert [r.clip_id for r in results] == ['matching', 'mirror']
    assert results[0].iou < results[1].iou
    assert results[0].structure_sim > results[1].structure_sim
    assert results[0].final_score == pytest.approx(results[0].geometric_score + 0.8 * results[0].structure_sim)
    assert results.timings['appearance_s'] >= 0


@pytest.mark.parametrize('mode', ['soft', 'medium', 'hard', 'exact'])
@pytest.mark.parametrize('dedupe,expected_ids', [('clip', {0, 1, 3, 4}), ('shot', {0, 1, 2})])
def test_appearance_pool_limits_keys_and_rows(tmp_path, monkeypatch, mode, dedupe, expected_ids):
    root = make_library(tmp_path / f'{mode}-{dedupe}', [(f'source{i}', 0, 'square') for i in range(6)])
    lib = Library.load(root)
    lib.objects['clip_id'] = ['A', 'A', 'A', 'B', 'B', 'C']
    lib.objects['shot_no'] = [0, 0, 1, 0, 0, 0]
    query = QueryObject.from_mask(_pattern(), lib.mask(0))
    seen = []
    original = lib.keyframe_path
    def record(keyframe_id):
        seen.append(int(keyframe_id.split(':')[0].removeprefix('source')))
        return original(keyframe_id)
    monkeypatch.setattr(lib, 'keyframe_path', record)
    cfg = replace(_config(), structure_weight=.3, pool_keys=2, rows_per_key=2, dedupe=dedupe)
    results = rank(lib, query, mode, params=cfg, k=10)
    assert set(seen) == expected_ids
    assert len(seen) == len(expected_ids)
    assert len(results) == 2
    assert all(r.object_id in expected_ids for r in results)


def test_appearance_spawn_pool_matches_inline(tmp_path):
    root = make_library(tmp_path / 'parallel', [(f'c{i}', 0, 'square') for i in range(10)])
    for i in range(10):
        image = _pattern()
        if i % 2:
            image = np.ascontiguousarray(image[:, ::-1])
        Image.fromarray(image).save(root / f'keyframe_{i}.jpg', quality=100)
    lib = Library.load(root)
    query = QueryObject.from_mask(_pattern(), lib.mask(0))
    cfg = replace(_config(), structure_weight=.4)
    inline = rank(lib, query, 'exact', params=cfg, k=10)
    parallel = rank(lib, query, 'exact', params=replace(cfg, workers=2), k=10)
    assert [r.object_id for r in inline] == [r.object_id for r in parallel]
    assert [r.final_score for r in inline] == pytest.approx([r.final_score for r in parallel])
    assert [r.structure_sim for r in inline] == pytest.approx([r.structure_sim for r in parallel])
    pool = retrieval._get_pool(2)
    rank(lib, query, 'exact', params=replace(cfg, workers=2), k=10)
    assert retrieval._get_pool(2) is pool


@pytest.mark.parametrize('missing', ['unknown_id', 'deleted_file', 'unreadable_file'])
@pytest.mark.parametrize('workers', [1, 2])
def test_missing_keyframes_contribute_no_appearance(tmp_path, monkeypatch, missing, workers):
    from matchcut_retriever import appearance

    root = make_library(tmp_path / 'pruned', [('missing', 0, 'square'), ('present', 0, 'square')])
    lib = Library.load(root)
    path = lib.keyframe_path('missing:0:0')
    if missing == 'unknown_id':
        lib.keyframe_lookup.pop('missing:0:0')
    elif missing == 'deleted_file':
        path.unlink()
    else:
        path.write_bytes(b'not a JPEG')
    query = QueryObject.from_mask(_pattern(), lib.mask(0))
    # Inline checks keep the face term active without an ONNX model. The
    # spawned variant verifies the missing-path marker survives serialization.
    monkeypatch.setattr(appearance, 'prepare_query_face', lambda _: (.4, None))
    monkeypatch.setattr(appearance, 'get_face_detector', lambda *a: (None, None))
    config = replace(_config(), workers=workers, structure_weight=.3,
                     face_weight=.3 if workers == 1 else 0)
    results = rank(lib, query, 'exact', params=config)
    by_clip = {row.clip_id: row for row in results}
    assert set(by_clip) == {'missing', 'present'}
    row = by_clip['missing']
    assert row.structure_sim is None and row.face_term is None
    assert row.candidate_face_yaw is None
    assert row.final_score == row.geometric_score
    assert by_clip['present'].structure_sim is not None
    if workers == 1:
        assert row.query_face_yaw == .4
        assert by_clip['present'].face_term == config.face_missing_score


def test_keyframe_decoder_failure_is_no_image(monkeypatch):
    from matchcut_retriever.appearance import load_keyframe

    def fail(*args):
        raise cv2.error('unreadable image')

    monkeypatch.setattr(cv2, 'imread', fail)
    assert load_keyframe('unreadable.jpg') is None
