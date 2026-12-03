"""Measure CPU structure reranking on generated images, with no model or dataset.

Run from the repository root:
    PYTHONPATH=src .venv/bin/python scripts/benchmark_appearance.py

Times include reading and decoding 450 synthetic 640x360 JPEG files and the
appearance stage, but exclude fixture generation. Face detection is disabled.
"""
from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from matchcut_retriever import retrieval
from matchcut_retriever.masks import rle_encode
from matchcut_retriever.retrieval import QueryObject, Result
from matchcut_retriever.retrieval_config import RetrievalConfig
from matchcut_retriever.shape import Similarity


class SyntheticLibrary:
    def __init__(self, root: Path, blob: bytes):
        self.root = root
        self.blob = blob

    def keyframe_path(self, keyframe_id):
        return self.root / f'{keyframe_id}.jpg'

    def mask_bytes(self, object_id):
        return self.blob


def run():
    height, width = 360, 640
    y, x = np.mgrid[:height, :width]
    gray = ((x // 8 + y // 11) % 2 * 150 + 40).astype(np.uint8)
    image = np.repeat(gray[:, :, None], 3, axis=2)
    mask = ((x - 320) / 150) ** 2 + ((y - 180) / 130) ** 2 <= 1
    query = QueryObject.from_mask(image, mask)
    config = RetrievalConfig(workers=8, structure_weight=.3, face_weight=0,
                             pool_keys=150, rows_per_key=3)
    rows = [Result(object_id=i, clip_id=f'clip{i // 3}', shot_no=0,
                   start_s=None, end_s=None, keyframe_id=str(i), t_s=0,
                   bbox=(170, 50, 471, 311), fingerprint_cosine=1, iou=1,
                   transform_cost=0, clip_cosine=None, geometric_score=1,
                   final_score=1, transform=Similarity(), transform_angle_deg=0,
                   transform_tx_px=0, transform_ty_px=0, transform_tx_frac=0,
                   transform_ty_frac=0, within_limits=True, mode='exact')
            for i in range(450)]
    encoded_ok, jpeg = cv2.imencode('.jpg', image)
    if not encoded_ok:
        raise RuntimeError('Could not encode synthetic image')
    try:
        with tempfile.TemporaryDirectory(prefix='appearance-benchmark-') as directory:
            root = Path(directory)
            for row in rows:
                (root / f'{row.keyframe_id}.jpg').write_bytes(jpeg.tobytes())
            lib = SyntheticLibrary(root, rle_encode(mask))
            durations = []
            for _ in range(4):
                started = time.perf_counter()
                output, status = retrieval._appearance_rerank(lib, query, rows, config)
                durations.append(time.perf_counter() - started)
                assert len(output) == 450 and all(row.structure_sim is not None for row in output)
            print('CPU synthetic: 450 rows, 150 keys, 640x360 JPEG, 8 spawn workers')
            print('Structure weight 0.3; face weight 0.0 (no YuNet inference)')
            print(f'Cold: {durations[0]:.3f} s')
            print('Warm: ' + ', '.join(f'{duration:.3f} s' for duration in durations[1:]))
            print(f'Warm median: {statistics.median(durations[1:]):.3f} s')
            print(f'Status: {status}')
    finally:
        # Only the pool created by this benchmark process is shut down.
        if retrieval._POOL is not None:
            retrieval._reset_pool(retrieval._POOL)


if __name__ == '__main__':
    run()
