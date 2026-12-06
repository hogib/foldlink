import math

import numpy as np
import pytest

from foldlink import tables
from foldlink.boxes import BOX_KEYS, box_features, extract
from foldlink.data import DATA_DIR, load_dataset


def blank(h=100, w=200):
    return np.zeros((h, w), dtype=np.uint8)


def test_single_rectangle():
    m = blank()
    m[10:30, 50:110] = 255  # 20 rows x 60 cols
    f = box_features(m)
    assert f["n_boxes"] == 1
    assert (f["x0"], f["x1"], f["y0"], f["y1"]) == (0.25, 0.55, 0.1, 0.3)
    assert f["w"] == pytest.approx(0.3)
    assert f["h"] == pytest.approx(0.2)
    assert f["box_area"] == pytest.approx(0.06)
    assert f["aspect"] == 3.0  # pixels, not relative units
    assert f["fill"] == 1.0
    assert f["mask_frac"] == pytest.approx(20 * 60 / 20000)
    assert (f["cx"], f["cy"]) == pytest.approx((0.4, 0.2))
    assert (f["dx"], f["dy"]) == pytest.approx((-0.1, -0.3))
    assert f["center_dist"] == pytest.approx(math.hypot(0.1, 0.3))


def test_fill_of_partial_box():
    m = blank()
    m[0:10, 0:10] = 255
    m[0:5, 0:5] = 0  # still one component (L shape), 75 of 100 pixels
    assert box_features(m)["fill"] == 0.75


def test_speckle_dropped():
    m = blank()
    m[10:30, 10:30] = 255
    m[90, 190] = 255  # one pixel, below 0.1 % of 20000
    f = box_features(m)
    assert f["n_boxes"] == 1
    assert f["mask_frac"] == pytest.approx(400 / 20000)


def test_largest_component_is_primary():
    m = blank()
    m[0:10, 0:10] = 255
    m[50:90, 100:180] = 255
    f = box_features(m)
    assert f["n_boxes"] == 2
    assert (f["x0"], f["y0"]) == (0.5, 0.5)
    assert f["mask_frac"] == pytest.approx((100 + 3200) / 20000)


def test_empty_mask():
    f = box_features(blank())
    assert f["n_boxes"] == 0
    assert f["mask_frac"] == 0
    assert all(math.isnan(f[k]) for k in BOX_KEYS)


def test_rgb_antialiased_edges_thresholded():
    m = np.zeros((100, 200, 3), dtype=np.uint8)
    m[10:30, 10:30] = 255
    m[30, 10:30] = 100  # edge pixels below threshold
    m[9, 10:30, 0] = 200  # one channel above threshold counts
    f = box_features(m)
    assert (f["y0"], f["y1"]) == (0.09, 0.3)


def test_table_roundtrip(tmp_path):
    rows = [
        {"dataset": "d", "image_id": "1", "group_id": None, "x": 0.5, "y": math.nan},
    ]
    path = tmp_path / "t.csv"
    tables.write(path, rows, params={"p": 1})
    (back,) = tables.read(path)
    assert back["image_id"] == "1" and back["x"] == 0.5
    assert math.isnan(back["group_id"]) and math.isnan(back["y"])
    assert (tmp_path / "t.csv.provenance.json").is_file()
    assert not (tmp_path / ".t.csv.partial").exists()


def test_table_refuses_empty(tmp_path):
    with pytest.raises(ValueError):
        tables.write(tmp_path / "t.csv", [], params={})
    assert not (tmp_path / "t.csv").exists()


real = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="datasets not downloaded")


@real
@pytest.mark.parametrize("name", ["cvc-clinicDB", "cvc-colonDB"])
def test_real_every_image_has_a_box(name):
    rows = extract(load_dataset(name))
    assert all(r["n_boxes"] >= 1 for r in rows)
    assert all(0 <= r["x0"] < r["x1"] <= 1 and 0 <= r["y0"] < r["y1"] <= 1 for r in rows)
