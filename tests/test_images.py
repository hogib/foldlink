import numpy as np
import pytest
from PIL import Image

from foldlink import tables
from foldlink.data import DATA_DIR, load_dataset
from foldlink.images import (
    HIST_BINS,
    THUMB,
    dhash,
    extract,
    hamming,
    histogram,
    image_features,
    phash,
    thumbnail,
)

rng = np.random.default_rng(0)


def rgb(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGB")


def smooth_scene(seed: int) -> np.ndarray:
    """Low-frequency random image, like an endoscopy frame at hash resolution."""
    coarse = np.random.default_rng(seed).uniform(0, 255, (6, 8, 3))
    return np.asarray(
        Image.fromarray(coarse.astype(np.uint8)).resize((384, 288), Image.Resampling.BICUBIC),
        dtype=float,
    )


def test_dhash_of_horizontal_gradient_is_all_ones():
    ramp = np.tile(np.linspace(0, 255, 90), (80, 1))
    assert dhash(rgb(np.dstack([ramp] * 3))).all()


def test_shapes_and_ranges():
    f = image_features(rgb(smooth_scene(1)))
    assert f["dhash"].shape == f["phash"].shape == (64,)
    assert f["dhash"].dtype == f["phash"].dtype == bool
    assert f["hist"].shape == (3 * HIST_BINS,)
    assert np.allclose(f["hist"].reshape(3, HIST_BINS).sum(axis=1), 1)
    assert f["thumb"].shape == (THUMB, THUMB)
    assert 0 <= f["thumb"].min() and f["thumb"].max() <= 1


def test_histogram_bins():
    h = histogram(rgb(np.full((10, 10, 3), [0, 128, 255])))
    h = h.reshape(3, HIST_BINS)
    assert h[0, 0] == h[1, HIST_BINS // 2] == h[2, -1] == 1


@pytest.mark.parametrize("hash_fn", [dhash, phash])
def test_hash_robust_to_noise_but_separates_scenes(hash_fn):
    a = smooth_scene(1)
    near = a + rng.normal(0, 4, a.shape) + 10  # sensor noise and a brightness shift
    assert hamming(hash_fn(rgb(a)), hash_fn(rgb(near))) <= 4
    others = [hamming(hash_fn(rgb(a)), hash_fn(rgb(smooth_scene(s)))) for s in range(2, 7)]
    assert min(others) >= 12


def test_thumbnail_correlates_with_noisy_copy():
    a = smooth_scene(1)
    t0 = thumbnail(rgb(a)).ravel()
    t1 = thumbnail(rgb(a + rng.normal(0, 8, a.shape))).ravel()
    t2 = thumbnail(rgb(smooth_scene(2))).ravel()
    assert np.corrcoef(t0, t1)[0, 1] > 0.99
    assert np.corrcoef(t0, t2)[0, 1] < 0.9


def test_hamming_broadcasts():
    a = np.zeros((3, 64), bool)
    b = np.ones(64, bool)
    assert hamming(a, b).tolist() == [64, 64, 64]


def test_arrays_roundtrip(tmp_path):
    arrays = {"image_id": np.array(["1", "2"]), "x": np.ones((2, 4), np.float32)}
    path = tmp_path / "a.npz"
    tables.write_arrays(path, arrays, params={})
    back = tables.read_arrays(path)
    assert back["image_id"].tolist() == ["1", "2"]
    assert np.array_equal(back["x"], arrays["x"])
    assert (tmp_path / "a.npz.provenance.json").is_file()
    assert not (tmp_path / ".a.npz.partial").exists()


def test_arrays_refuse_ragged_or_empty(tmp_path):
    with pytest.raises(ValueError, match="differ"):
        tables.write_arrays(tmp_path / "a.npz", {"a": np.ones(2), "b": np.ones(3)}, {})
    with pytest.raises(ValueError, match="empty"):
        tables.write_arrays(tmp_path / "a.npz", {"a": np.ones(0)}, {})
    assert not (tmp_path / "a.npz").exists()


real = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="datasets not downloaded")


@real
def test_real_clinicdb_rows_align():
    records = load_dataset("cvc-clinicDB")[:20]
    arrays = extract(records)
    assert arrays["image_id"].tolist() == [r.image_id for r in records]
    assert arrays["group_id"].tolist() == [r.group_id for r in records]
    assert arrays["thumb"].shape == (20, THUMB, THUMB)
