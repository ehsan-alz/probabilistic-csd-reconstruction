"""The network input must not depend on anything that was not measured.

Guards against the full-diagram scaling of the 2026-09 runs coming back: the
signal at every UNMEASURED pixel is replaced by extreme values, and the input
must stay the same to the last bit.  No data, model or GPU needed.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from csdrecon.ml import ray_peaks as P  # noqa: E402
from csdrecon.study import dataset, sampling  # noqa: E402

N = 100
STRATEGIES = ["grid", "random", *sampling.LINE_STRATEGIES]


def write_device(folder, Z, truth):
    d = os.path.join(str(folder), "numpy", "simulation")
    os.makedirs(d, exist_ok=True)
    x, y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
    np.save(os.path.join(d, P.SENSOR_GRID),
            np.stack([x.ravel(), y.ravel(), Z.ravel()], axis=1))
    np.save(os.path.join(d, P.GROUND_TRUTH), truth)
    return str(folder)


def net_input(folder, strategy):
    X, _ = sampling.build([folder], 8, 60, strategy=strategy, seed=0,
                          verbose=False)
    return X[0, :P.NET_CHANNELS]


@pytest.fixture
def signal():
    return np.random.default_rng(1).uniform(2.0, 3.0, (N, N))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_unmeasured_pixels_do_not_reach_the_network(tmp_path, signal,
                                                    strategy):
    truth = np.zeros((N, N))
    x = net_input(write_device(tmp_path / "a", signal, truth), strategy)
    seen = x[P.CH_VISITED] > 0
    assert 0 < seen.sum() < N * N
    other = np.where(seen, signal, 1e4)
    other[tuple(np.argwhere(~seen)[0])] = -1e4
    y = net_input(write_device(tmp_path / "b", other, truth), strategy)
    assert np.array_equal(x, y)
    # scaled by the measured points themselves, and zero elsewhere
    assert x[P.CH_SIGNAL][seen].min() == 0.0
    assert x[P.CH_SIGNAL][seen].max() == pytest.approx(1.0)
    assert not x[P.CH_SIGNAL][~seen].any()


def test_the_labels_do_not_reach_the_network(tmp_path, signal):
    a = net_input(write_device(tmp_path / "a", signal, np.zeros((N, N))),
                  "rays")
    b = net_input(write_device(tmp_path / "b", signal, np.ones((N, N))),
                  "rays")
    assert np.array_equal(a, b)


@pytest.mark.parametrize("tag", [None, "full_diagram_minmax"])
def test_a_split_scaled_by_the_full_diagram_is_refused(tmp_path, tag):
    path = str(tmp_path / "test.npz")
    extra = {} if tag is None else {"normalisation": tag}
    np.savez(path, X=np.zeros((1, 3, 4, 4)), Y=np.zeros((1, 4, 4)),
             samples=np.array(["sample_1"]), **extra)
    with pytest.raises(ValueError, match="full diagram"):
        dataset.load_split(path)
