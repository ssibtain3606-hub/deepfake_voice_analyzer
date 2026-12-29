"""Unit tests for pretrained W2V2-AASIST wrapper, model comparison, and Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.compare_models import (
    build_markdown_summary,
    collect_samples_from_dirs,
    compare_models,
)
from src.config import PROJECT_ROOT, load_config
from src.models.cnn import build_model
from src.pretrained import (
    W2V2_WINDOW_SAMPLES,
    is_pretrained_available,
    logits_to_fake_probability,
    pad_tile_fixed,
    split_w2v2_windows,
)


def _write_tone(path: Path, duration_sec: float = 2.0, freq: float = 300.0, sr: int = 16000) -> Path:
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    wav = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr)
    return path


def test_pad_tile_fixed_short_long_and_empty() -> None:
    empty = pad_tile_fixed(np.array([], dtype=np.float32))
    assert empty.shape == (W2V2_WINDOW_SAMPLES,)
    assert np.all(empty == 0.0)

    short = np.arange(1000, dtype=np.float32)
    tiled = pad_tile_fixed(short, max_len=3500)
    assert tiled.shape == (3500,)
    assert np.array_equal(tiled[:1000], short)
    assert np.array_equal(tiled[1000:2000], short)

    long = np.arange(5000, dtype=np.float32)
    cut = pad_tile_fixed(long, max_len=3500)
    assert cut.shape == (3500,)
    assert np.array_equal(cut, long[:3500])


def test_split_w2v2_windows() -> None:
    short = np.ones(16000, dtype=np.float32)
    w_short = split_w2v2_windows(short)
    assert len(w_short) == 1
    assert w_short[0][2].shape == (W2V2_WINDOW_SAMPLES,)

    long = np.ones(16000 * 9, dtype=np.float32)
    w_long = split_w2v2_windows(long)
    assert len(w_long) >= 3
    assert all(seg.shape == (W2V2_WINDOW_SAMPLES,) for _, _, seg in w_long)
    assert w_long[-1][1] == pytest.approx(float(len(long)))


def test_logits_to_fake_probability_label_order() -> None:
    # W2V2-AASIST convention: index 0 = spoof (fake), index 1 = bona fide (real)
    logits = np.array(
        [
            [5.0, -5.0],  # strongly fake
            [-5.0, 5.0],  # strongly real
            [0.0, 0.0],   # uncertain
        ],
        dtype=np.float32,
    )
    fake_probs, bona_logits = logits_to_fake_probability(logits)
    assert fake_probs.shape == (3,)
    assert bona_logits.shape == (3,)
    assert fake_probs[0] > 0.99
    assert fake_probs[1] < 0.01
    assert fake_probs[2] == pytest.approx(0.5, abs=1e-5)
    assert bona_logits[0] == pytest.approx(-5.0)
    assert bona_logits[1] == pytest.approx(5.0)


def test_is_pretrained_available_does_not_raise() -> None:
    status = is_pretrained_available(local_model_path="nonexistent_model.onnx")
    assert set(status.keys()) == {
        "onnxruntime_installed",
        "weights_cached",
        "cached_path",
        "ready_offline",
    }
    assert status["weights_cached"] is False
    assert status["ready_offline"] is False


def test_collect_samples_and_compare_models_cnn(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    fake_dir = tmp_path / "fake"
    _write_tone(real_dir / "r1.wav", freq=220.0)
    _write_tone(real_dir / "r2.wav", freq=260.0)
    _write_tone(fake_dir / "f1.wav", freq=440.0)
    _write_tone(fake_dir / "f2.wav", freq=520.0)

    df = collect_samples_from_dirs(real_dir, fake_dir)
    assert len(df) == 4
    assert int((df["label"] == 0).sum()) == 2
    assert int((df["label"] == 1).sum()) == 2

    cfg = load_config()
    model = build_model(cfg)
    ckpt = tmp_path / "dummy.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, ckpt)

    out_dir = tmp_path / "reports"
    summary = compare_models(
        df=df,
        config=cfg,
        models=["cnn"],
        output_dir=out_dir,
        dataset_label="Unit Test Voice Set",
        cnn_checkpoint=ckpt,
        cnn_threshold=0.5,
    )

    assert Path(summary["predictions_csv"]).exists()
    assert Path(summary["metrics_json"]).exists()
    assert Path(summary["markdown_report"]).exists()
    assert Path(summary["figure_path"]).exists()
    md = build_markdown_summary(summary["models"], "Unit Test Voice Set")
    assert "Custom CNN" in md
    assert "FP (Real→Fake)" in md


def test_kaggle_notebook_valid_json_and_syntax() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "02_kaggle_train.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"02_kaggle_train.ipynb:code_cell_{idx}", "exec")
