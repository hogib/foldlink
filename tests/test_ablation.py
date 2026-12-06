import json

import numpy as np
import pytest

from foldlink import ablation, tables


def fake_runs(root, monkeypatch, groups=ablation.GROUPS):
    models, scenes = root / "models", root / "scenes"
    monkeypatch.setattr(ablation, "MODELS_DIR", models)
    monkeypatch.setattr(ablation, "SCENES_DIR", scenes)
    rng = np.random.default_rng(0)
    for k, group in enumerate(groups):
        name = f"pairwise_d_{group}"
        (models / name).mkdir(parents=True)
        (scenes / name).mkdir(parents=True)
        model = {
            "feature_names": ["f"] * (k + 1),
            "pooled": {"pr_auc": 0.5 + 0.1 * k, "roc_auc": 0.8},
            "folds": [{"pr_auc": 0.4, "rounds": 10}, {"pr_auc": 0.6, "rounds": 12}],
        }
        (models / name / "metrics.json").write_text(json.dumps(model))
        label = rng.integers(0, 2, 50).astype(np.int8)
        tables.write_arrays(models / name / "oof.npz",
                            {"label": label, "p": rng.uniform(size=50)}, params={})  # fmt: skip
        pooled = {"ari": 0.7, "pair_precision": 0.6, "pair_recall": 0.9}
        (scenes / name / "metrics.json").write_text(
            json.dumps({s: {"pooled": pooled} for s in ablation.SETTINGS})
        )


def test_collect_and_table(tmp_path, monkeypatch):
    fake_runs(tmp_path, monkeypatch)
    summary, inputs = ablation.collect("d")
    assert list(summary) == ["box", "image", "all"]
    assert summary["all"]["features"] == 3 and summary["box"]["rounds"] == [10, 12]
    assert len(inputs) == 9
    md = ablation.table(summary)
    assert md.count("\n") == 5  # header, rule, three rows
    assert "| All features | 3 | 0.700 |" in md and "0.40–0.60" in md


def test_collect_reports_missing_run(tmp_path, monkeypatch):
    fake_runs(tmp_path, monkeypatch, groups=("box", "image"))
    with pytest.raises(FileNotFoundError, match="pairwise_d_all"):
        ablation.collect("d")


def test_plot_writes_png(tmp_path, monkeypatch):
    fake_runs(tmp_path, monkeypatch)
    summary, _ = ablation.collect("d")
    ablation.plot(summary, tmp_path / "pr.png")
    assert (tmp_path / "pr.png").read_bytes()[:4] == b"\x89PNG"
