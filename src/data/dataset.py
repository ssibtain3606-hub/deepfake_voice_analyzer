"""PyTorch Dataset and DataLoader builders for audio deepfake classification."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import PROJECT_ROOT, get_expected_num_samples, resolve_path
from src.features.audio_features import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    add_gaussian_noise,
    apply_spec_augment,
    crop_or_pad,
    extract_features_from_waveform,
    load_audio,
)
from src.utils import ensure_dir

logger = logging.getLogger(__name__)


def load_split_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load a split CSV file and normalize the path column name to ``filepath``.

    Supports both ``filepath`` and ``path`` column names so datasets prepared with
    external tools plug in without manual renaming.
    """
    resolved = Path(csv_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Split CSV not found: {resolved}. "
            "Run `python -m src.data.prepare_splits` or provide a valid CSV."
        )

    df = pd.read_csv(resolved)
    if "filepath" not in df.columns:
        if "path" in df.columns:
            df = df.rename(columns={"path": "filepath"})
        else:
            raise ValueError(
                f"Split CSV {resolved} must contain a 'filepath' (or 'path') column and a 'label' column."
            )

    if "label" not in df.columns:
        raise ValueError(f"Split CSV {resolved} is missing the required 'label' column.")

    df = df.copy()
    if df["label"].isna().any():
        raise ValueError(f"Split CSV {resolved} contains missing (NaN) values in 'label' column.")
    df["filepath"] = df["filepath"].astype(str).map(
        lambda p: str(resolve_path(p, base_dir=PROJECT_ROOT))
        if (not Path(p).is_absolute() and not Path(p).exists())
        else p
    )
    df["label"] = df["label"].astype(int)

    invalid_labels = set(df["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Split CSV {resolved} contains invalid labels: {sorted(invalid_labels)}. Expected 0 or 1.")

    return df


def compute_pos_weight(train_df: pd.DataFrame) -> float:
    """Compute ``pos_weight = n_negative / n_positive`` for ``BCEWithLogitsLoss``.

    With label 0 = real and label 1 = fake, this balances gradients when one class
    is far more common than the other (as in ASVspoof 2019 LA, where spoof >> bonafide).
    """
    n_real = int((train_df["label"] == 0).sum())
    n_fake = int((train_df["label"] == 1).sum())
    if n_fake == 0 or n_real == 0:
        logger.warning(
            "One class is missing in training split (real=%d, fake=%d); using pos_weight=1.0.",
            n_real,
            n_fake,
        )
        return 1.0
    weight = n_real / float(n_fake)
    logger.info("Computed pos_weight=%.4f (real=%d, fake=%d)", weight, n_real, n_fake)
    return weight


class AudioDeepfakeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset returning ``(feature_tensor, label_tensor)`` pairs for binary detection.

    Features have shape ``(1, n_mels, time)`` for ``log_mel`` or ``(1, n_mfcc, time)``
    for ``mfcc``. Labels are float32 scalars (0.0 = real, 1.0 = AI-generated/fake).
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        config: dict[str, Any],
        is_train: bool = False,
        cache_dir: Path | None = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.config = config
        self.is_train = is_train

        audio_cfg = config["audio"]
        feat_cfg = config["features"]
        aug_cfg = config.get("augmentation", {})

        self.sample_rate = int(audio_cfg["sample_rate"])
        self.target_samples = get_expected_num_samples(config)
        self.trim_silence = bool(audio_cfg.get("trim_silence", True))
        self.trim_top_db = float(audio_cfg.get("trim_top_db", 25.0))
        self.min_duration_seconds = float(audio_cfg.get("min_duration_seconds", 0.1))
        self.supported_extensions = config.get("data", {}).get(
            "supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS
        )

        self.feature_type = str(feat_cfg.get("feature_type", "log_mel")).lower()
        self.aug_enabled = bool(is_train and aug_cfg.get("enabled", False))
        self.aug_cfg = aug_cfg

        self.cache_dir = cache_dir
        if self.cache_dir is not None and not self.is_train:
            ensure_dir(self.cache_dir)

    def __len__(self) -> int:
        return len(self.df)

    def _cache_file_for(self, filepath: str) -> Path | None:
        """Build a deterministic cache path for a file's extracted feature array."""
        if self.cache_dir is None:
            return None
        feat_cfg = self.config["features"]
        key = (
            f"{filepath}|{self.feature_type}|{self.sample_rate}|{self.target_samples}|"
            f"{feat_cfg['n_fft']}|{feat_cfg['hop_length']}|{feat_cfg.get('win_length')}|"
            f"{feat_cfg['n_mels']}|{feat_cfg.get('f_min')}|{feat_cfg.get('f_max')}|"
            f"{feat_cfg['n_mfcc']}|{feat_cfg.get('normalize_per_sample', True)}|"
            f"{feat_cfg.get('norm_eps', 1e-6)}|{self.trim_silence}|{self.trim_top_db}"
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.npy"

    def _load_feature(self, filepath: str) -> np.ndarray:
        """Load waveform, optionally apply waveform noise, and extract 2D features."""
        use_noise = self.aug_enabled and float(self.aug_cfg.get("gaussian_noise_prob", 0.0)) > 0
        # Bypass disk cache when waveform-level noise or random cropping is active.
        cache_path = None if (self.is_train or use_noise) else self._cache_file_for(filepath)

        if cache_path is not None and cache_path.exists():
            return np.load(cache_path)

        waveform = load_audio(
            path=filepath,
            sample_rate=self.sample_rate,
            trim_silence=self.trim_silence,
            trim_top_db=self.trim_top_db,
            min_duration_seconds=self.min_duration_seconds,
            supported_extensions=self.supported_extensions,
        )
        waveform = crop_or_pad(
            waveform,
            target_num_samples=self.target_samples,
            random_crop=self.is_train,
        )

        if use_noise and np.random.random() < float(self.aug_cfg.get("gaussian_noise_prob", 0.0)):
            noise_std = float(self.aug_cfg.get("gaussian_noise_std", 0.005))
            waveform = add_gaussian_noise(waveform, noise_std=noise_std)

        feature = extract_features_from_waveform(
            waveform=waveform,
            config=self.config,
            feature_type=self.feature_type,
        )

        if cache_path is not None:
            np.save(cache_path, feature)

        return feature

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]
        filepath = str(row["filepath"])
        label = float(row["label"])

        feature = self._load_feature(filepath)

        if self.aug_enabled:
            feature = apply_spec_augment(
                feature,
                freq_mask_prob=float(self.aug_cfg.get("freq_mask_prob", 0.5)),
                freq_mask_param=int(self.aug_cfg.get("freq_mask_param", 16)),
                num_freq_masks=int(self.aug_cfg.get("num_freq_masks", 1)),
                time_mask_prob=float(self.aug_cfg.get("time_mask_prob", 0.5)),
                time_mask_param=int(self.aug_cfg.get("time_mask_param", 32)),
                num_time_masks=int(self.aug_cfg.get("num_time_masks", 2)),
            )

        feature_tensor = torch.from_numpy(feature.astype(np.float32, copy=False))
        label_tensor = torch.tensor(label, dtype=torch.float32)
        return feature_tensor, label_tensor


def create_dataloader(
    csv_path: str | Path,
    config: dict[str, Any],
    batch_size: int,
    is_train: bool = False,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], pd.DataFrame]:
    """Create a DataLoader and return ``(dataloader, dataframe)`` for a split CSV."""
    df = load_split_dataframe(csv_path)
    data_cfg = config.get("data", {})
    use_cache = bool(data_cfg.get("cache_features", False))
    cache_dir = resolve_path(config["paths"]["processed_data_dir"]) if use_cache else None

    dataset = AudioDeepfakeDataset(
        dataframe=df,
        config=config,
        is_train=is_train,
        cache_dir=cache_dir,
    )
    num_workers = int(data_cfg.get("num_workers", 2))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return loader, df
