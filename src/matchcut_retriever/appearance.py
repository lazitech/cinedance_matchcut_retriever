"""CPU appearance descriptors and optional YuNet face orientation.

Array functions use RGB images and pixel coordinates. Worker tasks carry paths,
RLE bytes and transforms, never a Library or detector instance.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import threading

import cv2
import numpy as np

from .masks import rle_decode
from .shape import Similarity, cover_fit_matrix


def alignment_matrix(candidate_shape, query_shape, transform: Similarity):
    """Compose exactly the cover-fit and canvas-centered mask transform."""
    query_wh = (query_shape[1], query_shape[0])
    cover = cover_fit_matrix((candidate_shape[1], candidate_shape[0]), query_wh)
    return transform.matrix(query_wh) @ np.vstack((cover, [0., 0., 1.]))


def grayscale(image):
    image = np.asarray(image, dtype=np.float32)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def structure_descriptor(gray, region, size=64, cells=4, bins=8):
    """128-D unsigned HOG: magnitude votes, linear bin interpolation, cell L2.

    Compute gradients before masking to avoid artificial silhouette edges.
    Cell positions are retained, making left/right layouts distinguishable.
    An empty/constant image has a zero descriptor (no evidence of similarity).
    """
    if size % cells:
        raise ValueError("descriptor size must be divisible by cells")
    bbox = _bbox(region)
    if bbox is None:
        return np.zeros(cells * cells * bins, dtype=np.float32)
    x0, y0, x1, y1 = bbox
    crop = grayscale(gray)[y0:y1, x0:x1]
    # Remove the DC level before resampling: float resize roundoff on a flat
    # bright image must not become a unit-normalized, spurious gradient cell.
    crop = crop - float(crop.min())
    contrast = float(crop.max())
    if contrast <= 1e-8:
        return np.zeros(cells * cells * bins, dtype=np.float32)
    crop = cv2.resize(crop / contrast, (size, size), interpolation=cv2.INTER_AREA)
    support = cv2.resize(np.asarray(region, np.uint8)[y0:y1, x0:x1],
                         (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy) * support
    magnitude[magnitude < 1e-6] = 0
    angles = (np.arctan2(gy, gx) % np.pi) * (bins / np.pi)
    lower = np.floor(angles).astype(np.int32)
    fraction = angles - lower
    yy, xx = np.indices((size, size))
    cell = ((yy // (size // cells)) * cells + xx // (size // cells)) * bins
    hist = np.bincount((cell + lower % bins).ravel(),
                       weights=(magnitude * (1 - fraction)).ravel(), minlength=cells*cells*bins)
    hist += np.bincount((cell + (lower + 1) % bins).ravel(),
                        weights=(magnitude * fraction).ravel(), minlength=cells*cells*bins)
    hist = hist.reshape(cells*cells, bins)
    hist /= np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-6)
    return hist.astype(np.float32).ravel()


def structure_similarity(query_image, candidate_image, query_mask, candidate_mask, transform):
    """Compare gradients in the dilated union of the aligned subject masks."""
    matrix = alignment_matrix(candidate_mask.shape, query_mask.shape, transform)
    output = (query_mask.shape[1], query_mask.shape[0])
    aligned_mask = cv2.warpAffine(np.asarray(candidate_mask, np.uint8), matrix, output,
                                  flags=cv2.INTER_NEAREST).astype(bool)
    region = np.asarray(query_mask, bool) | aligned_mask
    bbox = _bbox(region)
    if bbox is None:
        return 0.0
    x0, y0, x1, y1 = bbox
    radius = max(1, int(round(.03 * max(x1-x0, y1-y0))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    region = cv2.dilate(region.astype(np.uint8), kernel).astype(bool)
    aligned = cv2.warpAffine(grayscale(candidate_image), matrix, output,
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    q = structure_descriptor(query_image, region)
    c = structure_descriptor(aligned, region)
    denominator = float(np.linalg.norm(q) * np.linalg.norm(c))
    return float(np.clip(np.dot(q, c) / denominator, 0, 1)) if denominator > 1e-8 else 0.0


def face_yaw(face):
    """Screen-space yaw from a YuNet row, saturated to [-1, 1]."""
    iod = max(abs(float(face[6]) - float(face[4])), .25 * float(face[2]), 1e-8)
    raw = (float(face[8]) - (float(face[4]) + float(face[6])) / 2) / iod
    return float(np.clip(raw / .5, -1, 1))


def select_face(faces, mask, score_threshold=.6):
    """Largest face with at least half its entire box inside the subject."""
    eligible = []
    for face in (() if faces is None else faces):
        x, y, w, h = map(float, face[:4])
        if w <= 0 or h <= 0 or face[14] < score_threshold:
            continue
        x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x1, y1 = min(mask.shape[1], int(np.ceil(x+w))), min(mask.shape[0], int(np.ceil(y+h)))
        overlap = np.count_nonzero(mask[y0:y1, x0:x1]) if x1 > x0 and y1 > y0 else 0
        if overlap / (w*h) >= .5:
            eligible.append(face)
    return max(eligible, key=lambda row: float(row[2]*row[3])) if eligible else None


def map_face(face, matrix):
    """Map face landmarks and its box to the query canvas before measuring yaw."""
    result = np.asarray(face, dtype=float).copy()
    points = result[4:14].reshape(5, 2)
    result[4:14] = (points @ matrix[:, :2].T + matrix[:, 2]).ravel()
    x, y, w, h = result[:4]
    corners = np.array([[x, y], [x+w, y], [x, y+h], [x+w, y+h]])
    corners = corners @ matrix[:, :2].T + matrix[:, 2]
    low, high = corners.min(axis=0), corners.max(axis=0)
    result[:4] = [*low, *(high-low)]
    return result


def face_similarity(query_yaw, candidate_yaw, missing_score=.5):
    if query_yaw is None:
        return None
    return float(missing_score) if candidate_yaw is None else 1-min(1., abs(query_yaw-candidate_yaw)/2)


def resolve_face_model(hf_cache=None):
    if hf_cache is None:
        from .config import load_paths
        try:
            hf_cache = load_paths().hf_cache
        except FileNotFoundError:
            return None
    return str(Path(hf_cache) / "opencv_zoo" / "face_detection_yunet_2023mar.onnx")


@lru_cache(maxsize=4)
def get_face_detector(model, threshold=.6):
    """Lazily create one CPU detector per worker and configuration."""
    if not hasattr(cv2, "FaceDetectorYN"):
        return None, "unavailable: OpenCV lacks FaceDetectorYN"
    if not model or not Path(model).is_file():
        return None, f"unavailable: model file missing ({model or 'hf_cache not configured'})"
    try:
        detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320), float(threshold),
                                            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                                            target_id=cv2.dnn.DNN_TARGET_CPU)
    except (cv2.error, AttributeError) as exc:
        return None, f"unavailable: YuNet initialization failed: {exc}"
    return detector, None


_DETECT_LOCK = threading.Lock()


def detect_subject_face(image, mask, detector, threshold=.6, crop=False):
    """Detect in RGB, optionally using a padded object crop with short side >=160."""
    x0 = y0 = 0
    view = image
    if crop:
        bbox = _bbox(mask)
        if bbox is None:
            return None
        x0, y0, x1, y1 = bbox
        dx, dy = int(np.ceil((x1-x0)*.2)), int(np.ceil((y1-y0)*.2))
        x0, y0 = max(0, x0-dx), max(0, y0-dy)
        x1, y1 = min(mask.shape[1], x1+dx), min(mask.shape[0], y1+dy)
        view = image[y0:y1, x0:x1]
    old_h, old_w = view.shape[:2]
    scale = max(1., 160/min(old_h, old_w)) if crop else 1.
    if scale > 1:
        view = cv2.resize(view, (int(np.ceil(old_w*scale)), int(np.ceil(old_h*scale))))
    height, width = view.shape[:2]
    with _DETECT_LOCK:
        detector.setInputSize((width, height))
        _, faces = detector.detect(cv2.cvtColor(np.asarray(view, np.uint8), cv2.COLOR_RGB2BGR))
    if faces is None:
        return None
    inverse = np.array([[old_w/width, 0., x0], [0., old_h/height, y0]])
    faces = [map_face(face, inverse) for face in faces]
    return select_face(faces, mask, threshold)


def prepare_query_face(args):
    image, mask, model, threshold = args
    cv2.setNumThreads(1)
    detector, status = get_face_detector(model, threshold)
    if detector is None:
        return None, status
    try:
        face = detect_subject_face(image, mask, detector, threshold)
    except cv2.error as exc:
        return None, f"unavailable: YuNet detection failed: {exc}"
    return (face_yaw(face), None) if face is not None else (None, "no face in query subject")


def load_keyframe(path):
    """Load only selected keyframes; a missing image contributes no evidence."""
    if path is None:
        return None
    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None
    except (cv2.error, OSError):
        return None


def appearance_chunk(args):
    query_gray, query_mask, candidates, structure, query_yaw, model, threshold, missing = args
    cv2.setNumThreads(1)
    detector, detector_status = get_face_detector(model, threshold) if query_yaw is not None else (None, None)
    results = []
    for path, blob, transform in candidates:
        image = load_keyframe(path)
        if image is None:
            # No image is different from a readable image with no detected face:
            # neither appearance term contributes, including the missing-face prior.
            results.append((None, None, None, None))
            continue
        similarity = None
        yaw = None
        status = detector_status
        if image is not None:
            mask = rle_decode(blob)
            if structure:
                similarity = structure_similarity(query_gray, image, query_mask, mask, transform)
            if detector is not None:
                try:
                    face = detect_subject_face(image, mask, detector, threshold, crop=True)
                    if face is not None:
                        yaw = face_yaw(map_face(face, alignment_matrix(mask.shape, query_mask.shape, transform)))
                except cv2.error as exc:
                    status = f"unavailable: YuNet detection failed: {exc}"
        results.append((similarity, face_similarity(query_yaw, yaw, missing), yaw, status))
    return results
