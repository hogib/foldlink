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
