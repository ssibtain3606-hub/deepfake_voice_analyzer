"""Build speaker-disjoint CSV split files for ASVspoof 2019 LA or custom CSV datasets.

Official ASVspoof 2019 LA protocol line format (5 space-separated columns):
    <SPEAKER_ID> <AUDIO_FILE_NAME> - <SYSTEM_ID> <KEY>

where KEY is ``bonafide`` (label 0 = real) or ``spoof`` (label 1 = AI-generated/fake).

Example usage (ASVspoof 2019 LA):
    python -m src.data.prepare_splits --mode asvspoof2019_la --asvspoof-root data/raw/LA

Example usage (validating/normalizing an external dataset CSV such as WaveFake, FoR, or In-the-Wild):
    python -m src.data.prepare_splits --mode csv --input-csv data/raw/in_the_wild.csv --output-csv data/splits/in_the_wild_test.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path
from src.utils import ensure_dir, setup_logging

logger = logging.getLogger(__name__)

# Official ASVspoof 2019 LA label mapping required by the project specification.
ASVSPOOF_LABEL_MAP: dict[str, int] = {
    "bonafide": 0,
    "spoof": 1,
}

# Expected relative paths inside the extracted ASVspoof 2019 LA directory.
ASVSPOOF_SPLIT_SPECS: dict[str, tuple[str, str]] = {
    "train": (
        "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
        "ASVspoof2019_LA_train/flac",
    ),
    "val": (
        "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
        "ASVspoof2019_LA_dev/flac",
    ),
    "test": (
        "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
        "ASVspoof2019_LA_eval/flac",
    ),
}


def parse_asvspoof_protocol(
    protocol_path: Path,
    audio_dir: Path,
    audio_extension: str = ".flac",
    source_name: str = "asvspoof2019_la",
    verify_files: bool = True,
) -> pd.DataFrame:
    """Parse an ASVspoof 2019 LA protocol file into a standardized DataFrame."""
    if not protocol_path.exists():
        raise FileNotFoundError(
            f"ASVspoof protocol file not found: {protocol_path}\n"
            "See README.md for manual download and folder placement instructions."
        )
    if verify_files and not audio_dir.exists():
        raise FileNotFoundError(
            f"ASVspoof audio directory not found: {audio_dir}\n"
            "See README.md for manual download and folder placement instructions."
        )

    rows: list[dict[str, object]] = []
    missing_count = 0

    with protocol_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 5:
                raise ValueError(
                    f"Malformed protocol line {line_num} in {protocol_path}: expected 5 fields, got {len(parts)}"
                )

            speaker_id, file_id, _, system_id, key = parts[:5]
            key_lower = key.lower()
            if key_lower not in ASVSPOOF_LABEL_MAP:
                raise ValueError(
                    f"Unknown label '{key}' at line {line_num} in {protocol_path}. "
                    f"Expected one of {list(ASVSPOOF_LABEL_MAP)}."
                )

            audio_path = (audio_dir / f"{file_id}{audio_extension}").resolve()
            if verify_files and not audio_path.exists():
                missing_count += 1
                continue

            rows.append(
                {
                    "filepath": str(audio_path),
                    "label": ASVSPOOF_LABEL_MAP[key_lower],
                    "speaker_id": speaker_id,
                    "system_id": system_id,
                    "source": source_name,
                }
            )

    if missing_count > 0:
        logger.warning(
            "Skipped %d missing audio files listed in %s.",
            missing_count,
            protocol_path.name,
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(
            f"No valid audio entries were loaded from {protocol_path}. "
            "Check that audio files exist in the expected directory."
        )
    return df


def verify_speaker_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    """Ensure there is zero speaker overlap across train/val/test splits."""
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            name_a, name_b = split_names[i], split_names[j]
            speakers_a = set(splits[name_a]["speaker_id"].dropna().astype(str))
            speakers_b = set(splits[name_b]["speaker_id"].dropna().astype(str))
            overlap = speakers_a & speakers_b
            if overlap:
                sample = sorted(overlap)[:10]
                raise ValueError(
                    f"Speaker leakage detected between '{name_a}' and '{name_b}': "
                    f"{len(overlap)} overlapping speaker(s), e.g. {sample}"
                )
    logger.info("Speaker-disjoint check passed across splits: %s", ", ".join(split_names))


def log_split_summary(split_name: str, df: pd.DataFrame) -> None:
    """Log sample counts, class distribution, and unique speaker count for a split."""
    total = len(df)
    n_real = int((df["label"] == 0).sum())
    n_fake = int((df["label"] == 1).sum())
    speakers = df["speaker_id"].nunique() if "speaker_id" in df.columns else "N/A"
    logger.info(
        "Split %-5s | total=%6d | real(0)=%5d (%.1f%%) | fake(1)=%5d (%.1f%%) | speakers=%s",
        split_name,
        total,
        n_real,
        100.0 * n_real / max(total, 1),
        n_fake,
        100.0 * n_fake / max(total, 1),
        speakers,
    )


def prepare_asvspoof2019_splits(
    asvspoof_root: Path,
    splits_dir: Path,
    verify_files: bool = True,
) -> dict[str, Path]:
    """Generate official speaker-disjoint train.csv, val.csv, and test.csv files."""
    ensure_dir(splits_dir)
    dataframes: dict[str, pd.DataFrame] = {}

    for split_name, (protocol_rel, audio_rel) in ASVSPOOF_SPLIT_SPECS.items():
        protocol_path = asvspoof_root / protocol_rel
        audio_dir = asvspoof_root / audio_rel
        logger.info("Parsing %s split from %s ...", split_name, protocol_path)
        df = parse_asvspoof_protocol(
            protocol_path=protocol_path,
            audio_dir=audio_dir,
            verify_files=verify_files,
        )
        dataframes[split_name] = df
        log_split_summary(split_name, df)

    verify_speaker_disjoint(dataframes)

    saved_paths: dict[str, Path] = {}
    for split_name, df in dataframes.items():
        out_path = splits_dir / f"{split_name}.csv"
        df.to_csv(out_path, index=False)
        saved_paths[split_name] = out_path
        logger.info("Saved %s split CSV to %s", split_name, out_path)

    return saved_paths


def normalize_external_csv(
    input_csv: Path,
    output_csv: Path,
    audio_root: Path | None = None,
    source_name: str | None = None,
    verify_files: bool = True,
) -> Path:
    """Validate and normalize an external dataset CSV (Fake-or-Real, WaveFake, In-the-Wild).

    Accepts a CSV containing either ``filepath`` or ``path`` and integer/string ``label``
    (0 / real / bonafide vs 1 / fake / spoof). Writes a standardized CSV matching the
    project schema ``filepath,label[,speaker_id,system_id,source]``.
    """
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    path_col = "filepath" if "filepath" in df.columns else ("path" if "path" in df.columns else None)
    if path_col is None or "label" not in df.columns:
        raise ValueError(
            f"External CSV {input_csv} must contain ('filepath' or 'path') and 'label' columns. "
            f"Found columns: {list(df.columns)}"
        )

    string_label_map = {
        "0": 0,
        "0.0": 0,
        "real": 0,
        "bonafide": 0,
        "bona-fide": 0,
        "human": 0,
        "genuine": 0,
        "1": 1,
        "1.0": 1,
        "fake": 1,
        "spoof": 1,
        "ai": 1,
        "synthetic": 1,
    }

    normalized_rows: list[dict[str, object]] = []
    missing_count = 0

    for idx, row in df.iterrows():
        raw_path = Path(str(row[path_col]).strip())
        if not raw_path.is_absolute():
            base = audio_root if audio_root is not None else input_csv.parent
            raw_path = (base / raw_path).resolve()

        if verify_files and not raw_path.exists():
            missing_count += 1
            continue

        raw_label = str(row["label"]).strip().lower()
        if raw_label in string_label_map:
            label = string_label_map[raw_label]
        else:
            raise ValueError(f"Unrecognized label '{row['label']}' at row {idx} in {input_csv}.")

        normalized_rows.append(
            {
                "filepath": str(raw_path),
                "label": label,
                "speaker_id": row["speaker_id"] if "speaker_id" in df.columns else "unknown",
                "system_id": row["system_id"] if "system_id" in df.columns else "unknown",
                "source": source_name or (row["source"] if "source" in df.columns else input_csv.stem),
            }
        )

    if missing_count > 0:
        logger.warning("Skipped %d missing audio paths from %s.", missing_count, input_csv)

    out_df = pd.DataFrame(normalized_rows)
    if out_df.empty:
        raise ValueError(f"No valid rows remained after processing {input_csv}.")

    ensure_dir(output_csv.parent)
    out_df.to_csv(output_csv, index=False)
    log_split_summary(output_csv.stem, out_df)
    logger.info("Saved normalized external CSV to %s", output_csv)
    return output_csv


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for split preparation."""
    parser = argparse.ArgumentParser(description="Prepare CSV splits for Deep Fake Voice Analyzer.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=["asvspoof2019_la", "csv"],
        default="asvspoof2019_la",
        help="Dataset mode: official ASVspoof 2019 LA protocols or external CSV.",
    )
    parser.add_argument(
        "--asvspoof-root",
        type=str,
        default=None,
        help="Path to extracted ASVspoof 2019 LA folder (overrides config.yaml).",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=None,
        help="Output directory for train.csv/val.csv/test.csv (overrides config.yaml).",
    )
    parser.add_argument("--input-csv", type=str, default=None, help="Input CSV for --mode csv.")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV for --mode csv.")
    parser.add_argument(
        "--audio-root",
        type=str,
        default=None,
        help="Optional root directory for relative file paths in --mode csv.",
    )
    parser.add_argument("--source-name", type=str, default=None, help="Optional dataset name tag.")
    parser.add_argument(
        "--skip-file-check",
        action="store_true",
        help="Skip verifying that audio files exist on disk.",
    )
    return parser


def main() -> None:
    """CLI entry point for building split CSV files."""
    setup_logging()
    args = build_arg_parser().parse_args()
    config = load_config(args.config)

    if args.mode == "asvspoof2019_la":
        asvspoof_root = resolve_path(args.asvspoof_root or config["data"]["asvspoof_root"])
        splits_dir = resolve_path(args.splits_dir or config["paths"]["splits_dir"])
        prepare_asvspoof2019_splits(
            asvspoof_root=asvspoof_root,
            splits_dir=splits_dir,
            verify_files=not args.skip_file_check,
        )
    else:
        if not args.input_csv or not args.output_csv:
            raise ValueError("--input-csv and --output-csv are required when --mode csv is used.")
        audio_root = resolve_path(args.audio_root) if args.audio_root else None
        normalize_external_csv(
            input_csv=resolve_path(args.input_csv),
            output_csv=resolve_path(args.output_csv),
            audio_root=audio_root,
            source_name=args.source_name,
            verify_files=not args.skip_file_check,
        )


if __name__ == "__main__":
    main()
