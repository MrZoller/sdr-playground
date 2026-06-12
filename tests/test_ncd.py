"""Stage 6: Normalized Compression Distance + the compression baseline classifier.

NCD is checked against its defining properties (identity ~0, unrelated ~1,
roughly symmetric); the classifier is checked to beat chance on well-separated
classes. This module is torch-free.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdrkit import metrics
from ml.ncd_baseline import NCDClassifier, build_set, frame_to_bytes, remap_predictions


# --------------------------------------------------------------------------- #
# NCD properties
# --------------------------------------------------------------------------- #

def _rand_bytes(n, seed):
    return np.random.default_rng(seed).integers(0, 256, n).astype(np.uint8).tobytes()


def test_ncd_identity_is_small():
    """Compressing a string with itself saves almost everything -> NCD ~ 0."""
    x = _rand_bytes(500, 0)
    assert metrics.ncd(x, x) < 0.2


def test_ncd_unrelated_is_near_one():
    """Two independent random strings don't compress jointly -> NCD ~ 1."""
    x = _rand_bytes(500, 1)
    y = _rand_bytes(500, 2)
    d = metrics.ncd(x, y)
    assert 0.8 < d <= 1.1
    assert d > metrics.ncd(x, x)


def test_ncd_roughly_symmetric():
    x = (b"ABCD" * 80)
    y = _rand_bytes(320, 3)
    assert abs(metrics.ncd(x, y) - metrics.ncd(y, x)) < 0.1


def test_ncd_similar_closer_than_dissimilar():
    """A structured string is closer to itself than to random noise."""
    s = (b"ABCD" * 100)
    r = _rand_bytes(400, 4)
    assert metrics.ncd(s, s) < metrics.ncd(s, r)


@pytest.mark.parametrize("comp", ["zlib", "bz2", "lzma"])
def test_compressed_size_and_compressors(comp):
    data = b"hello world " * 50
    assert metrics.compressed_size(data, comp) < len(data)  # it compressed
    # NCD with each compressor still satisfies identity ~ 0.
    assert metrics.ncd(data, data, compressor=comp) < 0.3


def test_unknown_compressor_raises():
    with pytest.raises(ValueError):
        metrics.compressed_size(b"x", "nope")


# --------------------------------------------------------------------------- #
# Frame quantization + classifier
# --------------------------------------------------------------------------- #

def test_frame_to_bytes_length():
    frame = (np.random.default_rng(0).standard_normal(128)
             + 1j * np.random.default_rng(1).standard_normal(128))
    b = frame_to_bytes(frame)
    assert isinstance(b, bytes)
    assert len(b) == 2 * 128   # int8 I and Q interleaved


def test_ncd_classifier_beats_chance_on_easy_classes():
    """NCD k-NN separates 3 distinct modulations at high SNR well above chance."""
    classes = ["BPSK", "AM-DSB", "WBFM"]
    ref_f, ref_l, _ = build_set(classes, 18, (12, 18), seed=0)
    test_f, test_l, _ = build_set(classes, 12, (12, 18), seed=100)
    clf = NCDClassifier(k=3).fit(ref_f, ref_l)
    acc = float(np.mean(clf.predict(test_f) == test_l))
    assert acc > 0.7   # chance is 1/3


def test_ncd_classifier_predict_shape():
    classes = ["BPSK", "QPSK"]
    ref_f, ref_l, _ = build_set(classes, 6, (10, 18), seed=1)
    test_f, _, _ = build_set(classes, 4, (10, 18), seed=2)
    pred = NCDClassifier(k=1).fit(ref_f, ref_l).predict(test_f)
    assert pred.shape == (8,)
    assert set(pred.tolist()) <= {0, 1}


def test_remap_predictions_reorders_and_drops_unknown():
    """CNN (checkpoint order) predictions remap into the requested class order."""
    ckpt_classes = ["BPSK", "QPSK", "QAM16", "WBFM"]
    local_classes = ["WBFM", "BPSK"]            # subset, reordered
    # CNN predicted indices into ckpt_classes: WBFM, BPSK, QAM16(absent), BPSK.
    cnn_pred = np.array([3, 0, 2, 0])
    out = remap_predictions(cnn_pred, ckpt_classes, local_classes)
    # WBFM->0, BPSK->1, QAM16->-1 (absent), BPSK->1.
    assert out.tolist() == [0, 1, -1, 1]


def test_knn_vote_tie_goes_to_nearest_not_lowest_class():
    """A tied vote must fall back to the nearest neighbor's label;
    bincount().argmax() alone would always pick the lowest class index."""
    from ml.ncd_baseline import _knn_vote
    assert _knn_vote(np.array([2, 1, 0])) == 2      # 1-1-1 tie -> nearest wins
    assert _knn_vote(np.array([1, 2, 2])) == 2      # clear majority still wins
    assert _knn_vote(np.array([3, 1, 1, 3])) == 3   # 2-2 tie -> nearest wins
