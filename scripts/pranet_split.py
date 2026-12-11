"""Leakage in the CVC-ClinicDB split distributed with PraNet (run from the repository root):

    uv run python -I scripts/pranet_split.py --train TrainDataset.zip --test TestDataset.zip

The PraNet archives (Google Drive links in the README of github.com/DengPingFan/PraNet)
hold 550 ClinicDB training images among the 1,450 of ``TrainDataset/image`` and 62
ClinicDB test images in ``TestDataset/CVC-ClinicDB/images``, named by frame number. The
archives are read in place, never extracted. The script

1. checks that the numbered files are the frames of the copy used here (same numbers,
   disjoint, 612 in all, and each image correlates with the local frame of that number),
2. counts, with the sequence ids of the local metadata, the test images that have frames
   of their sequence in the training set, and how close the closest one is.

Writes ``data/reports/pranet_split_cvc-clinicDB/{summary.json, per_image.csv,
provenance.json}`` and exits nonzero if it has nothing to report.
"""

import argparse
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from foldlink import provenance, tables
from foldlink.baselines import similarity
from foldlink.data import load_dataset

OUT = Path("data/reports/pranet_split_cvc-clinicDB")
THUMB = (48, 36)


def numbered(archive: zipfile.ZipFile, folder: str) -> dict[str, str]:
    """Frame number -> member name for the ``<number>.png`` files directly in ``folder``."""
    found = {}
    for name in archive.namelist():
        m = re.fullmatch(re.escape(folder) + r"/(\d+)\.png", name)
        if m:
            found[m.group(1)] = name
    return found


def thumb(image: Image.Image) -> np.ndarray:
    grey = np.asarray(image.convert("L").resize(THUMB, Image.Resampling.BILINEAR), dtype=float)
    return (grey - grey.mean()).ravel()


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, required=True, help="PraNet TrainDataset.zip")
    ap.add_argument("--test", type=Path, required=True, help="PraNet TestDataset.zip")
    args = ap.parse_args(argv)

    records = load_dataset("cvc-clinicDB")
    index = {r.image_id: k for k, r in enumerate(records)}
    seq = np.array([r.group_id for r in records])
    with zipfile.ZipFile(args.train) as ztrain, zipfile.ZipFile(args.test) as ztest:
        train = numbered(ztrain, "TrainDataset/image")
        test = numbered(ztest, "TestDataset/CVC-ClinicDB/images")
        if not train or not test:
            print("no numbered ClinicDB files found in the archives", file=sys.stderr)
            return 1
        match = {}
        for archive, members in ((ztrain, train), (ztest, test)):
            for number, member in members.items():
                if number not in index:
                    continue
                with Image.open(io.BytesIO(archive.read(member))) as theirs, \
                        Image.open(records[index[number]].image_path) as ours:
                    match[number] = correlation(thumb(theirs), thumb(ours))
    overlap = set(train) & set(test)
    unknown = (set(train) | set(test)) - set(index)
    corr = np.array(list(match.values()))
    identity = {
        "train_images": len(train), "test_images": len(test),
        "in_both": len(overlap), "numbers_not_in_local_copy": len(unknown),
        "local_frames_in_neither": len(set(index) - set(train) - set(test)),
        "thumbnail_correlation_min": float(corr.min()),
        "thumbnail_correlation_median": float(np.median(corr)),
        "frames_below_0.9": int((corr < 0.9).sum()),
    }
    print(json.dumps(identity, indent=2), flush=True)
    if overlap or unknown:
        print("the split does not map onto the local frames", file=sys.stderr)
        return 1

    is_train = np.zeros(len(records), dtype=bool)
    is_train[[index[n] for n in train]] = True
    is_test = np.zeros(len(records), dtype=bool)
    is_test[[index[n] for n in test]] = True
    frame = np.array([int(r.image_id) for r in records])
    S = similarity("histogram")
    rows = []
    for k in np.flatnonzero(is_test):
        mates = np.flatnonzero((seq == seq[k]) & is_train)
        others = np.flatnonzero((seq != seq[k]) & is_train)
        rows.append({
            "image_id": records[k].image_id, "sequence_id": int(seq[k]),
            "sequence_frames": int((seq == seq[k]).sum()),
            "sequence_frames_in_training": len(mates),
            "nearest_training_frame_gap": int(np.abs(frame[mates] - frame[k]).min()) if len(mates) else "",
            "max_similarity_same_sequence": float(S[k, mates].max()) if len(mates) else "",
            "max_similarity_other_sequences": float(S[k, others].max()),
        })  # fmt: skip
    leaked = [r for r in rows if r["sequence_frames_in_training"]]
    gaps = np.array([r["nearest_training_frame_gap"] for r in leaked])
    test_seqs, train_seqs = set(seq[is_test].tolist()), set(seq[is_train].tolist())
    summary = {
        "identity": identity,
        "test_images": len(rows),
        "test_images_with_sequence_in_training": len(leaked),
        "test_images_with_adjacent_frame_in_training": int((gaps == 1).sum()),
        "test_images_with_frame_within_2_in_training": int((gaps <= 2).sum()),
        "nearest_training_frame_gap_median": float(np.median(gaps)) if len(gaps) else None,
        "sequences": int(len(np.unique(seq))),
        "sequences_with_test_images": len(test_seqs),
        "sequences_in_both_training_and_test": len(test_seqs & train_seqs),
        "sequences_only_in_test": len(test_seqs - train_seqs),
        "sequence_frames_in_training_median": float(np.median(
            [r["sequence_frames_in_training"] for r in rows])),
        "nearest_same_sequence_more_similar_than_any_other": int(sum(
            r["max_similarity_same_sequence"] > r["max_similarity_other_sequences"]
            for r in leaked)),
    }  # fmt: skip
    if OUT.exists():
        print(f"{OUT} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = OUT.with_name(f".{OUT.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    inputs = [args.train, args.test, Path("data/cvc-clinicDB/metadata.csv")]
    tables.write(tmp / "per_image.csv", rows, params=vars(args), inputs=inputs)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", vars(args), inputs=inputs)
    tmp.rename(OUT)
    print(json.dumps({k: v for k, v in summary.items() if k != "identity"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
