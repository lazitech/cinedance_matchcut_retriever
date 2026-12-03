"""Pruned keyframe indices filter stale objects before either coarse search."""
from dataclasses import replace
import logging

import numpy as np
import pandas as pd
import pytest

from matchcut_retriever.library import build_pca
from matchcut_retriever.retrieval import Library, QueryObject, rank
from matchcut_retriever.retrieval_config import RetrievalConfig
from test_language_filter import _metadata
from test_retrieval import make_library


@pytest.mark.parametrize('mode', ['soft', 'medium', 'hard', 'exact'])
@pytest.mark.parametrize('coarse_method', ['exact', 'pca'])
def test_absent_keyframe_filtered_before_shortlist(tmp_path, caplog, mode, coarse_method):
    root = make_library(tmp_path / 'library', [('pruned', 0, 'square'), ('present', 0, 'square')])
    _metadata(root, 2)
    if coarse_method == 'pca':
        build_pca(root, dim=2)
    intact = Library.load(root)
    np.testing.assert_array_equal(intact.keyframe_present, [True, True])
    query = QueryObject.from_mask(np.zeros((80, 120, 3), np.uint8), intact.mask(0))
    config = RetrievalConfig(workers=1, coarse_n=1, coarse_method=coarse_method,
                             pca_shortlist_factor=1, min_subject_score=0, languages=(),
                             structure_weight=0, face_weight=0)
    config = replace(config, levels={name: replace(level, coarse_n=1)
                                     for name, level in config.levels.items()})
    # With all keyframes present, preserve the usual object-id tie order.
    assert rank(intact, query, mode, params=config, k=1)[0].object_id == 0
    keyframes_path = root / 'keyframes.parquet'
    keyframes = pd.read_parquet(keyframes_path)
    keyframes.iloc[1:].to_parquet(keyframes_path, index=False)
    with caplog.at_level(logging.INFO, logger='matchcut_retriever.retrieval'):
        library = Library.load(root)
        np.testing.assert_array_equal(library.keyframe_present, [False, True])
        assert library.keyframe_present.dtype == bool
        assert not library.keyframe_present.flags.writeable
        cached_mask = library.keyframe_present
        # Even a one-row shortlist must find the indexed alternative; filtering
        # only after coarse search would instead return nothing here.
        for _ in range(2):
            results = rank(library, query, mode, params=config, k=1)
            assert [row.object_id for row in results] == [1]
            assert library.keyframe_present is cached_mask
    messages = [record.getMessage() for record in caplog.records if 'keyframe index excludes' in record.getMessage()]
    assert messages == ['keyframe index excludes 1 of 2 objects without a keyframe']


def test_no_indexed_keyframes_returns_empty_results(tmp_path):
    root = make_library(tmp_path / 'empty-index', [('pruned', 0, 'square')])
    path = root / 'keyframes.parquet'
    pd.read_parquet(path).iloc[:0].to_parquet(path, index=False)
    library = Library.load(root)
    query = QueryObject.from_mask(np.zeros((80, 120, 3), np.uint8), library.mask(0))
    assert not rank(library, query, 'exact', params=RetrievalConfig(workers=1))
