"""Array-only descriptor and fake-detector checks; no model downloads."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from matchcut_retriever import appearance as ap
from matchcut_retriever.masks import rle_encode
from matchcut_retriever.retrieval import Library, QueryObject, rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from matchcut_retriever.shape import Similarity, cover_fit_matrix
from test_retrieval import make_library


def pattern():
    mask = np.zeros((128, 160), bool)
    mask[30:100, 30:130] = True
    image = np.full((128, 160, 3), 40, np.float32)
    image[40:87, 40:48] = 130
    image[40:48, 40:70] = 130
    return image, mask


def test_structure_layout_brightness_and_contrast():
    image, mask = pattern()
    same = ap.structure_similarity(image, image, mask, mask, Similarity())
    mirror = ap.structure_similarity(image, image[:, ::-1], mask, mask, Similarity())
    changed = ap.structure_similarity(image, image*1.4+25, mask, mask, Similarity())
    assert same > .999
    assert mirror < same - .3
    assert changed == pytest.approx(same, abs=1e-5)
    assert ap.structure_descriptor(ap.grayscale(image), mask).shape == (128,)


def test_structure_uses_matched_translation():
    image, mask = pattern()
    shifted_image = np.roll(image, 15, axis=1)
    shifted_mask = np.roll(mask, 15, axis=1)
    aligned = ap.structure_similarity(image, shifted_image, mask, shifted_mask, Similarity(tx=-15))
    unaligned = ap.structure_similarity(image, shifted_image, mask, shifted_mask, Similarity())
    assert aligned > .999
    assert unaligned < aligned - .1


def test_cover_fit_and_centered_rotation_share_mask_coordinates():
    transform = Similarity(1.2, .2, 11, -7)
    matrix = ap.alignment_matrix((80, 100), (120, 200), transform)
    points = np.array([[0, 0], [25, 50], [100, 80]], dtype=float)
    cover = cover_fit_matrix((100, 80), (200, 120))
    expected = transform.apply(points @ cover[:, :2].T + cover[:, 2], (200, 120))
    np.testing.assert_allclose(points @ matrix[:, :2].T + matrix[:, 2], expected)
    # Identity after a 2x cover-fit with a vertical crop.
    image, mask = pattern()
    candidate = np.full((84, 80, 3), 40, np.float32)
    candidate[10:74] = cv2.resize(image, (80, 64), interpolation=cv2.INTER_AREA)
    cmask = np.zeros((84, 80), np.uint8)
    cmask[10:74] = cv2.resize(mask.astype(np.uint8), (80, 64), interpolation=cv2.INTER_NEAREST)
    assert ap.structure_similarity(image, candidate, mask, cmask, Similarity()) > .9


def test_gradients_outside_region_and_constant_images():
    image, mask = pattern()
    region = np.zeros_like(mask)
    region[32:96, 32:128] = True
    region[55:80, 90:115] = False
    other = image.copy()
    other[62:73, 97:108] = 230
    np.testing.assert_allclose(ap.structure_descriptor(image, region), ap.structure_descriptor(other, region), atol=1e-7)
    blank = np.full_like(image, 80)
    assert ap.structure_similarity(blank, blank, mask, mask, Similarity()) == 0


def face(nose=25, x=10, y=10, w=40, h=40, score=.9):
    return np.array([x, y, w, h, 20, 25, 30, 25, nose, 30, 20, 40, 30, 40, score], dtype=float)


@pytest.mark.parametrize('nose,expected', [(25, 0), (27, .4), (35, 1), (15, -1)])
def test_yaw_proxy_and_clipping(nose, expected):
    assert ap.face_yaw(face(nose)) == pytest.approx(expected)


def test_yaw_iod_floor_and_face_terms():
    row = face(30, w=80)
    assert ap.face_yaw(row) == pytest.approx(.5)
    assert ap.face_similarity(1, -1) == 0
    assert ap.face_similarity(-.4, -.4) == 1
    assert ap.face_similarity(.4, None, .27) == .27
    assert ap.face_similarity(None, .4) is None


def test_selection_mask_overlap_threshold_and_largest():
    mask = np.zeros((100, 100), bool)
    mask[10:60, 10:60] = True
    eligible = face(w=40, h=40)
    outside = face(x=55, w=40, h=40)
    low_score = face(w=50, h=50, score=.59)
    small = face(w=20, h=20)
    assert ap.select_face([outside, small, low_score, eligible], mask) is eligible
    # Exactly 50% qualifies; denominator includes off-canvas box area.
    half = face(x=-10, y=10, w=40, h=40)
    assert ap.select_face([half], mask) is half
    assert ap.select_face([face(x=-11)], mask) is None


class FakeDetector:
    def __init__(self, rows=None, callback=None):
        self.rows, self.callback = rows, callback
        self.sizes = []

    def setInputSize(self, size):
        self.sizes.append(size)

    def detect(self, bgr):
        return 1, self.callback(bgr) if self.callback else self.rows


def test_detection_crop_upscale_and_landmark_mapping():
    image = np.full((100, 100, 3), [5, 10, 20], np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[30:50, 30:50] = True
    original = face(40, x=32, y=32, w=12, h=12)
    original[4:14] = [35, 36, 43, 36, 40, 40, 36, 43, 42, 43]
    def detect(bgr):
        np.testing.assert_array_equal(bgr[0, 0], [20, 10, 5])
        # Object bbox expanded by 4 px on each side, then enlarged to 160px.
        forward = np.array([[160/28, 0, -26*160/28], [0, 160/28, -26*160/28]])
        return [ap.map_face(original, forward)]
    detector = FakeDetector(callback=detect)
    got = ap.detect_subject_face(image, mask, detector, crop=True)
    assert detector.sizes == [(160, 160)]
    np.testing.assert_allclose(got, original)


def test_missing_model_and_missing_opencv_are_unavailable(tmp_path, monkeypatch):
    model = str(tmp_path/'absent.onnx')
    image, mask = pattern()
    yaw, status = ap.prepare_query_face((image, mask, model, .6))
    assert yaw is None and status.startswith('unavailable: model file missing')
    ap.get_face_detector.cache_clear()
    monkeypatch.delattr(cv2, 'FaceDetectorYN')
    assert 'lacks FaceDetectorYN' in ap.get_face_detector(model, .6)[1]
    ap.get_face_detector.cache_clear()


def test_query_face_off_and_missing_candidate_score(tmp_path, monkeypatch):
    image, mask = pattern()
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (FakeDetector(), None))
    assert ap.prepare_query_face((image, mask, None, .6)) == (None, 'no face in query subject')
    # A larger face outside the subject must not replace the subject's face.
    row = face(58, x=40, y=40, w=30, h=30)
    row[4:14] = [48, 48, 58, 48, 58, 54, 48, 60, 58, 60]
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (FakeDetector([row]), None))
    yaw, status = ap.prepare_query_face((image, mask, None, .6))
    assert yaw == 1 and status is None
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (FakeDetector(), None))
    monkeypatch.setattr(ap, 'load_keyframe', lambda _: image.astype(np.uint8))
    result = ap.appearance_chunk((None, mask, [('fake', rle_encode(mask), Similarity())],
                                  False, yaw, None, .6, .23))[0]
    assert result[:3] == (None, .23, None)


def test_candidate_yaw_is_measured_after_match_transform(monkeypatch):
    image, mask = pattern()
    detected = face(30)
    transform = Similarity(angle=np.pi)
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (FakeDetector(), None))
    monkeypatch.setattr(ap, 'load_keyframe', lambda _: image)
    monkeypatch.setattr(ap, 'detect_subject_face', lambda *a, **kw: detected)
    result = ap.appearance_chunk((None, mask, [('fake', rle_encode(mask), transform)],
                                  False, -1, None, .6, .5))[0]
    assert result[2] == pytest.approx(-1)
    assert result[1] == pytest.approx(1)


def test_rank_face_unavailable_or_no_query_face_keeps_structure(tmp_path, monkeypatch):
    root = make_library(tmp_path/'lib', [('a', 0, 'square')])
    lib = Library.load(root)
    query = QueryObject.from_mask(np.full((80, 120, 3), 30, np.uint8), lib.mask(0))
    cfg = RetrievalConfig(workers=1, structure_weight=.3, face_weight=.3, face_model=str(tmp_path/'missing.onnx'))
    results = rank(lib, query, 'exact', params=cfg)
    assert 'face: unavailable:' in results.appearance
    assert results[0].face_term is None and results[0].structure_sim is not None
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (FakeDetector(), None))
    results = rank(lib, query, 'exact', params=cfg)
    assert results.appearance == 'structure 0.30; face: no face in query subject'
    assert results[0].query_face_yaw is None and results[0].face_term is None
    monkeypatch.setattr(ap, 'load_keyframe', lambda _: pytest.fail('disabled terms loaded image'))
    results = rank(lib, query, 'exact', params=replace(cfg, structure_weight=0))
    assert results[0].structure_sim is None


def test_rank_face_scores_and_yaws_with_injected_detector(tmp_path, monkeypatch):
    root = make_library(tmp_path/'faces', [('opposite', 0, 'square'), ('missing', 0, 'square')])
    lib = Library.load(root)
    query = QueryObject.from_mask(np.full((80, 120, 3), 30, np.uint8), lib.mask(0))
    qface = face(60, x=50, y=32, w=16, h=16)
    qface[4:14] = [52, 36, 60, 36, 60, 40, 54, 43, 60, 43]
    opposite = qface.copy()
    opposite[8] = 52
    # Candidate crop is [43:77, 23:57], enlarged from 34 to 160px.
    crop_matrix = np.array([[160/34, 0, -43*160/34], [0, 160/34, -23*160/34]])
    outputs = iter([[qface], [ap.map_face(opposite, crop_matrix)], None])
    detector = FakeDetector(callback=lambda _: next(outputs))
    monkeypatch.setattr(ap, 'get_face_detector', lambda *a: (detector, None))
    cfg = RetrievalConfig(workers=1, structure_weight=0, face_weight=.3, face_missing_score=.23)
    results = rank(lib, query, 'exact', params=cfg)
    assert [r.clip_id for r in results] == ['missing', 'opposite']
    by_clip = {r.clip_id: r for r in results}
    assert by_clip['missing'].face_term == .23
    assert by_clip['missing'].candidate_face_yaw is None
    assert by_clip['opposite'].candidate_face_yaw == pytest.approx(-1)
    assert by_clip['opposite'].face_term == pytest.approx(0)
    assert results.appearance == 'face 0.30 (query yaw 1.00)'
    for row in results:
        assert row.query_face_yaw == 1
        assert row.final_score == pytest.approx(row.geometric_score + .3*row.face_term)
        assert row.to_dict()['face_term'] == row.face_term


def test_detector_is_lazy_cached_and_cpu_only(tmp_path, monkeypatch):
    model = tmp_path/'fake.onnx'
    model.touch()
    calls = []
    class Factory:
        @staticmethod
        def create(*args, **kwargs):
            calls.append((args, kwargs))
            return FakeDetector()
    monkeypatch.setattr(cv2, 'FaceDetectorYN', Factory)
    ap.get_face_detector.cache_clear()
    try:
        first = ap.get_face_detector(str(model), .6)
        assert first[0] is ap.get_face_detector(str(model), .6)[0]
        assert len(calls) == 1
        assert calls[0][1]['target_id'] == cv2.dnn.DNN_TARGET_CPU
    finally:
        ap.get_face_detector.cache_clear()


def test_rank_dict_accepts_nested_and_flat_appearance(tmp_path):
    root = make_library(tmp_path/'dict', [('a', 0, 'square'), ('b', 0, 'square')])
    lib = Library.load(root)
    query = QueryObject.from_mask(np.full((80, 120, 3), 30, np.uint8), lib.mask(0))
    params = {'workers': 1, 'appearance': {'structure_weight': .1, 'face_weight': 0,
                                          'pool_keys': 1, 'rows_per_key': 1}}
    result = rank(lib, query, 'exact', params=params)
    assert len(result) == 1 and result.appearance == 'structure 0.10'
    result = rank(lib, query, 'exact', params={**params, 'structure_weight': 0})
    assert len(result) == 2 and result.appearance == 'off'
