"""Evaluate and compare Custom CNN vs. Pretrained W2V2-AASIST on the same audio set.

Ideal for testing your own mic recordings (real = 0) and modern TTS / voice-clone
clips (fake = 1), generating honest metrics, error tables, and report-ready plots.

Examples:
    # From two folders (easiest for self-recorded voice tests):
    python -m src.compare_models --real-dir data/my_voice/real --fake-dir data/my_voice/fake

    # From an existing split CSV (filepath,label):
    python -m src.compare_models --csv data/splits/test.csv

    # Compare only the Custom CNN (offline, no W2V2-AASIST download):
    python -m src.compare_models --csv data/splits/test.csv --models cnn
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import load_config, resolve_path
from src.data.dataset import load_split_dataframe
from src.evaluate import compute_classification_metrics
from src.features.audio_features import DEFAULT_SUPPORTED_EXTENSIONS
from src.inference import predict_detailed
from src.pretrained import is_pretrained_available, predict_w2v2_detailed
from src.utils import ensure_dir, setup_logging

logger = logging.getLogger(__name__)


def collect_samples_from_dirs(
    real_dir: str | Path,
    fake_dir: str | Path,
    supported_extensions: tuple[str, ...] | list[str] = DEFAULT_SUPPORTED_EXTENSIONS,
) -> pd.DataFrame:
    """Build a ``filepath,label`` DataFrame from separate real and fake audio folders."""
    allowed = {ext.lower() for ext in supported_extensions}
    rows: list[dict[str, Any]] = []

    for label, folder in ((0, Path(real_dir)), (1, Path(fake_dir))):
        if not folder.exists():
            raise FileNotFoundError(f"Audio folder not found: {folder}")
        if not folder.is_dir():
            raise NotADirectoryError(f"Expected a directory, got: {folder}")

        for item in sorted(folder.rglob("*")):
            if item.is_file() and item.suffix.lower() in allowed:
                rows.append({"filepath": str(item.resolve()), "label": label})

    if not rows:
        raise ValueError(
            f"No supported audio files ({', '.join(sorted(allowed))}) found in "
            f"'{real_dir}' or '{fake_dir}'."
        )

    return pd.DataFrame(rows)


def _evaluate_model_on_dataframe(
    model_key: str,
    df: pd.DataFrame,
    config: dict[str, Any],
    threshold: float,
    checkpoint_path: Path | None = None,
    w2v2_onnx_path: Path | None = None,
    auto_download_w2v2: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one model across every audio file in ``df`` and compute metrics."""
    y_true: list[int] = []
    y_probs: list[float] = []
    latencies_ms: list[float] = []
    records: list[dict[str, Any]] = []
    skipped = 0

    for _, row in df.iterrows():
        filepath = str(row["filepath"])
        true_label = int(row["label"])
        t0 = time.perf_counter()

        try:
            if model_key == "cnn":
                res = predict_detailed(
                    path=filepath,
                    checkpoint_path=checkpoint_path,
                    threshold=threshold,
                )
            elif model_key == "w2v2_aasist":
                res = predict_w2v2_detailed(
                    path=filepath,
                    threshold=threshold,
                    local_model_path=w2v2_onnx_path,
                    auto_download=auto_download_w2v2,
                    trim_silence=False,  # Matches upstream W2V2-AASIST preprocessing
                    min_duration_seconds=float(config["audio"].get("min_duration_seconds", 0.1)),
                    supported_extensions=config.get("data", {}).get(
                        "supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS
                    ),
                )
            else:
                raise ValueError(f"Unknown model key '{model_key}'. Choose 'cnn' or 'w2v2_aasist'.")
        except Exception as exc:
            skipped += 1
            logger.warning("[%s] Skipping '%s': %s", model_key, Path(filepath).name, exc)
            records.append(
                {
                    "filepath": filepath,
                    "filename": Path(filepath).name,
                    "true_label": true_label,
                    f"{model_key}_fake_prob": np.nan,
                    f"{model_key}_pred": np.nan,
                    f"{model_key}_correct": False,
                    f"{model_key}_latency_ms": np.nan,
                    f"{model_key}_error": str(exc),
                }
            )
            continue

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prob = float(res["fake_probability"])
        pred = int(prob >= threshold)

        y_true.append(true_label)
        y_probs.append(prob)
        latencies_ms.append(elapsed_ms)
        records.append(
            {
                "filepath": filepath,
                "filename": Path(filepath).name,
                "true_label": true_label,
                f"{model_key}_fake_prob": round(prob, 6),
                f"{model_key}_pred": pred,
                f"{model_key}_correct": bool(pred == true_label),
                f"{model_key}_latency_ms": round(elapsed_ms, 1),
                f"{model_key}_error": "",
            }
        )

    if not y_true:
        raise RuntimeError(f"Model '{model_key}' failed on all {len(df)} audio files.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_probs_arr = np.asarray(y_probs, dtype=float)
    metrics = compute_classification_metrics(y_true_arr, y_probs_arr, threshold=threshold)

    real_probs = y_probs_arr[y_true_arr == 0]
    fake_probs = y_probs_arr[y_true_arr == 1]

    cm = np.asarray(metrics["confusion_matrix"])
    metrics["model"] = model_key
    metrics["skipped_files"] = skipped
    metrics["false_positives"] = int(cm[0, 1])  # real flagged as fake
    metrics["false_negatives"] = int(cm[1, 0])  # fake missed as real
    metrics["avg_latency_ms"] = round(float(np.mean(latencies_ms)), 1)
    metrics["real_prob_mean"] = float(np.mean(real_probs)) if real_probs.size else None
    metrics["real_prob_median"] = float(np.median(real_probs)) if real_probs.size else None
    metrics["fake_prob_mean"] = float(np.mean(fake_probs)) if fake_probs.size else None
    metrics["fake_prob_median"] = float(np.median(fake_probs)) if fake_probs.size else None
    metrics["_y_true"] = y_true_arr.tolist()
    metrics["_y_probs"] = y_probs_arr.tolist()

    return metrics, records


def build_markdown_summary(
    results: dict[str, dict[str, Any]],
    dataset_label: str,
) -> str:
    """Format a report-ready Markdown comparison table across evaluated models."""
    lines = [
        f"# Model Comparison Report — {dataset_label}",
        "",
        "| Model | N | Thr | Accuracy | Precision | Recall | F1 | ROC-AUC | EER (%) | FP (Real→Fake) | FN (Fake→Real) | Avg ms/clip |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model_key, m in results.items():
        display = "Custom CNN" if model_key == "cnn" else "W2V2-AASIST (ONNX)"
        auc = f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A"
        eer = f"{m['eer'] * 100:.2f}" if m.get("eer") is not None else "N/A"
        lines.append(
            f"| {display} | {m['n_samples']} | {m['threshold']:.2f} | "
            f"{m['accuracy'] * 100:.1f}% | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {auc} | {eer} | {m['false_positives']} | "
            f"{m['false_negatives']} | {m['avg_latency_ms']:.1f} |"
        )

    lines.extend(["", "## Score Distributions (Fake Probability)", ""])
    lines.append("| Model | Real Mean (Median) | Fake Mean (Median) |")
    lines.append("| --- | :---: | :---: |")
    for model_key, m in results.items():
        display = "Custom CNN" if model_key == "cnn" else "W2V2-AASIST (ONNX)"
        r_str = (
            f"{m['real_prob_mean']:.3f} ({m['real_prob_median']:.3f})"
            if m.get("real_prob_mean") is not None
            else "N/A"
        )
        f_str = (
            f"{m['fake_prob_mean']:.3f} ({m['fake_prob_median']:.3f})"
            if m.get("fake_prob_mean") is not None
            else "N/A"
        )
        lines.append(f"| {display} | {r_str} | {f_str} |")

    return "\n".join(lines) + "\n"


def plot_comparison_figure(
    results: dict[str, dict[str, Any]],
    save_path: Path,
    dataset_label: str,
) -> Path:
    """Save side-by-side confusion matrices, score distributions, and ROC curves."""
    ensure_dir(save_path.parent)
    model_keys = list(results.keys())
    n_models = len(model_keys)

    fig, axes = plt.subplots(n_models, 3, figsize=(15, 4.4 * n_models), squeeze=False)

    for row_idx, key in enumerate(model_keys):
        m = results[key]
        display = "Custom CNN" if key == "cnn" else "W2V2-AASIST (ONNX)"
        y_true = np.asarray(m["_y_true"], dtype=int)
        y_probs = np.asarray(m["_y_probs"], dtype=float)
        cm = np.asarray(m["confusion_matrix"])
        thr = float(m["threshold"])

        # Col 0: Confusion Matrix
        ax_cm = axes[row_idx, 0]
        im = ax_cm.imshow(cm, cmap="Blues", interpolation="nearest")
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Real (0)", "Fake (1)"])
        ax_cm.set_yticklabels(["Real (0)", "Fake (1)"])
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("True")
        ax_cm.set_title(f"{display} — Confusion Matrix (thr={thr:.2f})")
        thresh_val = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh_val else "black",
                    fontsize=12,
                    fontweight="bold",
                )

        # Col 1: Fake Probability Distribution
        ax_hist = axes[row_idx, 1]
        real_p = y_probs[y_true == 0]
        fake_p = y_probs[y_true == 1]
        bins = np.linspace(0.0, 1.0, 21)
        if real_p.size:
            ax_hist.hist(real_p, bins=bins, alpha=0.6, color="#16a34a", label=f"Real (n={real_p.size})")
        if fake_p.size:
            ax_hist.hist(fake_p, bins=bins, alpha=0.6, color="#dc2626", label=f"Fake (n={fake_p.size})")
        ax_hist.axvline(thr, color="#111827", linestyle="--", linewidth=1.4, label=f"Thr={thr:.2f}")
        ax_hist.set_xlim(0.0, 1.0)
        ax_hist.set_xlabel("Predicted Fake Probability")
        ax_hist.set_ylabel("Clip Count")
        ax_hist.set_title(f"{display} — Score Distribution")
        ax_hist.legend(loc="upper center", fontsize=8)
        ax_hist.grid(True, axis="y", linestyle="--", alpha=0.35)

        # Col 2: ROC Curve
        ax_roc = axes[row_idx, 2]
        if m.get("roc_auc") is not None and m.get("eer") is not None:
            fpr, tpr, _ = roc_curve(y_true, y_probs, pos_label=1)
            ax_roc.plot(fpr, tpr, color="#2563eb", lw=2.0, label=f"AUC={m['roc_auc']:.3f}, EER={m['eer']*100:.1f}%")
            ax_roc.plot([0, 1], [0, 1], color="#888888", linestyle="--", lw=1.0)
            ax_roc.legend(loc="lower right")
        else:
            ax_roc.text(0.5, 0.5, "Single class present\n(ROC undefined)", ha="center", va="center")
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.02)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"{display} — ROC Curve")
        ax_roc.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(f"Model Comparison — {dataset_label}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def compare_models(
    df: pd.DataFrame,
    config: dict[str, Any],
    models: list[str],
    output_dir: Path,
    dataset_label: str = "Custom Voice Test",
    cnn_checkpoint: Path | None = None,
    cnn_threshold: float | None = None,
    w2v2_onnx_path: Path | None = None,
    w2v2_threshold: float = 0.5,
    skip_download: bool = False,
) -> dict[str, Any]:
    """Run requested models on ``df`` and save CSV, JSON, Markdown, and figure outputs."""
    ensure_dir(output_dir)
    figures_dir = ensure_dir(output_dir / "figures")

    c_thr = (
        float(cnn_threshold)
        if cnn_threshold is not None
        else float(config.get("inference", {}).get("threshold", 0.5))
    )

    results: dict[str, dict[str, Any]] = {}
    merged_df = df[["filepath", "label"]].copy()
    merged_df["filename"] = merged_df["filepath"].map(lambda p: Path(str(p)).name)
    merged_df = merged_df.rename(columns={"label": "true_label"})

    for key in models:
        if key == "w2v2_aasist":
            status = is_pretrained_available(local_model_path=w2v2_onnx_path)
            if not status["onnxruntime_installed"]:
                logger.warning(
                    "Skipping 'w2v2_aasist': onnxruntime is not installed. "
                    "Install with: pip --python .\\.venv\\Scripts\\python.exe install onnxruntime"
                )
                continue
            if skip_download and not status["weights_cached"]:
                logger.warning(
                    "Skipping 'w2v2_aasist': weights not cached locally and --skip-download was set."
                )
                continue

        thr = c_thr if key == "cnn" else float(w2v2_threshold)
        logger.info("Evaluating model '%s' on %d clips (threshold=%.2f)...", key, len(df), thr)
        metrics, records = _evaluate_model_on_dataframe(
            model_key=key,
            df=df,
            config=config,
            threshold=thr,
            checkpoint_path=cnn_checkpoint,
            w2v2_onnx_path=w2v2_onnx_path,
            auto_download_w2v2=not skip_download,
        )
        results[key] = metrics

        rec_df = pd.DataFrame(records).drop(columns=["filename", "true_label"])
        merged_df = merged_df.merge(rec_df, on="filepath", how="left")

    if not results:
        raise RuntimeError("No models were successfully evaluated.")

    # Save per-clip predictions CSV (inspect exact errors for your report).
    pred_csv = output_dir / "my_voice_predictions.csv"
    merged_df.to_csv(pred_csv, index=False)

    # Save plot before stripping raw arrays.
    fig_path = plot_comparison_figure(
        results=results,
        save_path=figures_dir / "model_comparison.png",
        dataset_label=dataset_label,
    )

    # Save JSON without large raw arrays.
    clean_results = {
        k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
        for k, v in results.items()
    }
    json_path = output_dir / "model_comparison.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset_label": dataset_label,
                "n_input_files": int(len(df)),
                "models": clean_results,
            },
            fh,
            indent=2,
        )

    # Save Markdown summary table.
    md_text = build_markdown_summary(clean_results, dataset_label=dataset_label)
    md_path = output_dir / "model_comparison.md"
    md_path.write_text(md_text, encoding="utf-8")

    logger.info("Saved per-clip predictions to %s", pred_csv)
    logger.info("Saved comparison JSON to %s", json_path)
    logger.info("Saved comparison Markdown to %s", md_path)
    logger.info("Saved comparison figure to %s", fig_path)
    print("\n" + md_text)

    return {
        "predictions_csv": str(pred_csv),
        "metrics_json": str(json_path),
        "markdown_report": str(md_path),
        "figure_path": str(fig_path),
        "models": clean_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare Custom CNN vs. Pretrained W2V2-AASIST on the same audio dataset."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--csv", type=str, default=None, help="CSV with filepath,label columns")
    parser.add_argument("--real-dir", type=str, default=None, help="Folder of real human recordings")
    parser.add_argument("--fake-dir", type=str, default=None, help="Folder of AI-generated/fake clips")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["cnn", "w2v2_aasist"],
        default=["cnn", "w2v2_aasist"],
        help="Models to evaluate (default: both cnn and w2v2_aasist).",
    )
    parser.add_argument("--cnn-checkpoint", type=str, default=None, help="Override CNN checkpoint path")
    parser.add_argument("--cnn-threshold", type=float, default=None, help="Override CNN decision threshold")
    parser.add_argument("--w2v2-onnx", type=str, default=None, help="Optional local path to w2v2-aasist.onnx")
    parser.add_argument("--w2v2-threshold", type=float, default=0.5, help="W2V2-AASIST fake-prob threshold")
    parser.add_argument("--skip-download", action="store_true", help="Do not download W2V2-AASIST if uncached")
    parser.add_argument("--dataset-label", type=str, default="Custom Voice Test", help="Label for report title")
    parser.add_argument("--output-dir", type=str, default="reports", help="Directory for output files")
    return parser


def main() -> None:
    setup_logging()
    args = build_arg_parser().parse_args()
    config = load_config(args.config)

    if args.csv:
        df = load_split_dataframe(resolve_path(args.csv))
    elif args.real_dir and args.fake_dir:
        exts = config.get("data", {}).get("supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS)
        df = collect_samples_from_dirs(
            real_dir=resolve_path(args.real_dir),
            fake_dir=resolve_path(args.fake_dir),
            supported_extensions=exts,
        )
    else:
        raise ValueError("Provide either --csv OR both --real-dir and --fake-dir.")

    compare_models(
        df=df,
        config=config,
        models=args.models,
        output_dir=resolve_path(args.output_dir),
        dataset_label=args.dataset_label,
        cnn_checkpoint=resolve_path(args.cnn_checkpoint) if args.cnn_checkpoint else None,
        cnn_threshold=args.cnn_threshold,
        w2v2_onnx_path=resolve_path(args.w2v2_onnx) if args.w2v2_onnx else None,
        w2v2_threshold=args.w2v2_threshold,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
