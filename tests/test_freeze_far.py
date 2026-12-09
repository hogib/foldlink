import numpy as np
import pytest
from PIL import Image

from foldlink import data, freeze


@pytest.mark.parametrize("dataset,tags,ok", [
    ("cvc-clinicDB", [], True),
    ("cvc-colonDB", ["freeze-1"], True),
    ("cvc-colonDB", [], False),
    ("far-polyp-seg", ["freeze-1"], False),  # an earlier freeze cannot unlock FAR
    ("far-polyp-seg", ["freeze-2"], True),
    ("far-polyp-seg", ["freeze-3"], True),
    ("far-polyp-seg", ["freeze-2x", "freezer"], False),
])  # fmt: skip
def test_freeze_requirement(dataset, tags, ok):
    if ok:
        freeze.require(dataset, tags)
    else:
        with pytest.raises(PermissionError):
            freeze.require(dataset, tags)


def far_tree(root, layout):
    for patient, names in layout.items():
        for sub in ("Polyp", "BinaryMask", "Healthy"):
            (root / "Dataset" / f"Patient{patient}" / sub).mkdir(parents=True)
        for n in names:
            for sub in ("Polyp", "BinaryMask"):
                Image.fromarray(np.zeros((4, 5, 3), np.uint8)).save(
                    root / "Dataset" / f"Patient{patient}" / sub / n)
        Image.fromarray(np.zeros((4, 5, 3), np.uint8)).save(
            root / "Dataset" / f"Patient{patient}" / "Healthy" / "h.jpg")


def test_far_loader_orders_by_patient_and_name(tmp_path):
    far_tree(tmp_path, {10: ["b.jpg", "a.jpg"], 2: ["z.jpg"], 3: []})
    recs = data.load_far(tmp_path)
    assert [r.image_id for r in recs] == ["1", "2", "3"]
    assert [(r.group_id, r.image_path.name) for r in recs] == [(2, "z.jpg"), (10, "a.jpg"), (10, "b.jpg")]
    assert all(r.mask_path.parent.name == "BinaryMask" and r.mask_path.name == r.image_path.name
               for r in recs)  # fmt: skip


def test_far_loader_needs_every_mask(tmp_path):
    far_tree(tmp_path, {1: ["a.jpg"]})
    (tmp_path / "Dataset" / "Patient1" / "BinaryMask" / "a.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        data.load_far(tmp_path)


def test_far_is_gated_before_loading(tmp_path, monkeypatch):
    far_tree(tmp_path / "far-polyp-seg", {1: ["a.jpg"]})
    monkeypatch.setattr(freeze, "freeze_tags", lambda: ["freeze-1"])
    with pytest.raises(PermissionError):
        data.load_dataset("far-polyp-seg", data_dir=tmp_path)
    monkeypatch.setattr(freeze, "freeze_tags", lambda: ["freeze-2"])
    assert len(data.load_dataset("far-polyp-seg", data_dir=tmp_path)) == 1


def test_transfer_score_perfect_and_merged():
    from foldlink.transfer import score

    groups = np.repeat(np.arange(6), 3)
    labels = {"foldlink": groups.copy(), "merged": np.zeros(18, int), "split": np.arange(18)}
    s = score(groups, labels, replicates=50)
    assert s["foldlink"]["pair_precision"] == 1.0 and s["foldlink"]["pair_recall"] == 1.0
    assert s["merged"]["pair_recall"] == 1.0 and s["merged"]["pair_precision"] < 0.2
    assert s["split"]["pair_recall"] == 0.0 and s["split"]["recall_minus_foldlink_ci95"] == [-1.0, -1.0]
    assert s["foldlink"]["recall_ci95"] == [1.0, 1.0]


def test_far_grouped_splits_read_transfer_columns(tmp_path):
    import csv

    from foldlink.segment import split_folds

    groups = np.repeat(np.arange(8), 2)
    recs = [data.ImageRecord("far-polyp-seg", str(k + 1), None, None, int(g))
            for k, g in enumerate(groups)]  # fmt: skip
    path = tmp_path / "scenes.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "scene_foldlink"])
        w.writeheader()
        for r in recs:  # scenes join patient pairs
            w.writerow({"image_id": r.image_id, "scene_foldlink": r.group_id // 2})
    folds = split_folds(recs, "scene", n_folds=4, grouped={"scene": (path, "scene_foldlink")})
    for trn, val in folds:
        assert not set(groups[trn] // 2) & set(groups[val] // 2)
    for trn, val in split_folds(recs, "sequence", n_folds=4):  # patients
        assert not set(groups[trn]) & set(groups[val])


def test_far_cv_only_in_the_grid():
    from foldlink.segment import cmd_cv

    with pytest.raises(ValueError):
        cmd_cv("random", smoke=True, dataset="far-polyp-seg")


def test_visits_split_patients_by_date_and_score_against_them():
    from pathlib import Path

    from foldlink.transfer import score, visits

    names = ["1402-07-299325212-1.jpg", "1402-07-291111111-2.jpg", "1403-01-251115395-3.jpg",
             "1402-01-010000000-4.jpg"]  # fmt: skip
    groups = np.array([1, 1, 1, 2])
    v = visits([Path(n) for n in names], groups)
    assert v[0] == v[1] and v[1] != v[2] and len(set(v)) == 3
    s = score(groups, {"foldlink": v.copy()}, replicates=20, truth=v)
    assert s["foldlink"]["pair_recall"] == 1.0 and s["foldlink"]["pair_precision"] == 1.0
    assert visits([Path("x.jpg")], np.array([1])) is None
