from pathlib import Path

import pytest

from foldlink import download
from foldlink.data import DATA_DIR, load_clinicdb, load_colondb, load_dataset

HEADER = "frame_id,sequence_id,tif_image_path,tif_mask_path,png_image_path,png_mask_path\n"


def make_clinicdb(root: Path, frames: dict[int, int]) -> None:
    """Fake ClinicDB layout: ``frames`` maps frame id to sequence id."""
    for sub in ("Original", "Ground Truth"):
        (root / "PNG" / sub).mkdir(parents=True)
    lines = [HEADER]
    for frame, seq in frames.items():
        for sub in ("Original", "Ground Truth"):
            (root / "PNG" / sub / f"{frame}.png").touch()
        lines.append(
            f"{frame},{seq},TIFF/Original/{frame}.tif,TIFF/Ground Truth/{frame}.tif,"
            f"PNG/Original/{frame}.png,PNG/Ground Truth/{frame}.png\n"
        )
    (root / "metadata.csv").write_text("".join(lines))


def make_colondb(root: Path, frames: list[int]) -> None:
    for sub in ("images", "masks"):
        (root / "CVC-ColonDB" / sub).mkdir(parents=True)
        for frame in frames:
            (root / "CVC-ColonDB" / sub / f"{frame}.png").touch()


def test_clinicdb_records(tmp_path):
    make_clinicdb(tmp_path, {10: 1, 2: 1, 100: 5})
    records = load_clinicdb(tmp_path)
    assert [r.image_id for r in records] == ["2", "10", "100"]  # numeric order
    assert [r.group_id for r in records] == [1, 1, 5]
    assert records[0].image_path == tmp_path / "PNG/Original/2.png"
    assert records[0].mask_path == tmp_path / "PNG/Ground Truth/2.png"
    assert {r.dataset for r in records} == {"cvc-clinicDB"}


def test_clinicdb_missing_mask_raises(tmp_path):
    make_clinicdb(tmp_path, {1: 1, 2: 1})
    (tmp_path / "PNG/Ground Truth/2.png").unlink()
    with pytest.raises(FileNotFoundError, match="1 files missing"):
        load_clinicdb(tmp_path)


def test_clinicdb_empty_raises(tmp_path):
    make_clinicdb(tmp_path, {})
    with pytest.raises(FileNotFoundError, match="no images"):
        load_clinicdb(tmp_path)


def test_colondb_records(tmp_path):
    make_colondb(tmp_path, [3, 1, 20])
    records = load_colondb(tmp_path)
    assert [r.image_id for r in records] == ["1", "3", "20"]
    assert all(r.group_id is None for r in records)
    assert records[0].mask_path == tmp_path / "CVC-ColonDB/masks/1.png"


def test_colondb_missing_mask_raises(tmp_path):
    make_colondb(tmp_path, [1, 2])
    (tmp_path / "CVC-ColonDB/masks/1.png").unlink()
    with pytest.raises(FileNotFoundError):
        load_colondb(tmp_path)


def test_unknown_dataset_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("kvasir", tmp_path)


def test_download_checks_then_renames(tmp_path, monkeypatch):
    def fake(handle, output_dir):
        make_colondb(Path(output_dir), [1, 2])

    monkeypatch.setattr(download.kagglehub, "dataset_download", fake)
    assert download.download("cvc-colonDB", tmp_path) == 2
    assert (tmp_path / "cvc-colonDB/provenance.json").is_file()
    assert not (tmp_path / ".cvc-colonDB.partial").exists()


def test_download_bad_payload_leaves_no_target(tmp_path, monkeypatch):
    def fake(handle, output_dir):
        make_colondb(Path(output_dir), [])

    monkeypatch.setattr(download.kagglehub, "dataset_download", fake)
    with pytest.raises(FileNotFoundError):
        download.download("cvc-colonDB", tmp_path)
    assert not (tmp_path / "cvc-colonDB").exists()


def test_download_skips_existing(tmp_path, monkeypatch):
    make_colondb(tmp_path / "cvc-colonDB", [1])
    monkeypatch.setattr(download.kagglehub, "dataset_download", pytest.fail)
    assert download.download("cvc-colonDB", tmp_path) == 1


def test_download_unknown_name():
    assert download.main(["kvasir"]) == 2


# Checks against the real downloads; skipped when data/ is absent.

real = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="datasets not downloaded")


@real
def test_real_clinicdb():
    records = load_dataset("cvc-clinicDB")
    assert len(records) == 612
    assert len({r.group_id for r in records}) == 29


@real
def test_real_colondb():
    assert len(load_dataset("cvc-colonDB")) == 380
