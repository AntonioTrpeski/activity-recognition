"""Build and load the data manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..logging_utils import get_logger
from .skeleton import count_frames, extract_action_code, extract_subject_id

logger = get_logger(__name__)

MANIFEST_COLUMNS = [
    "path",
    "subject",
    "action",
    "class_name",
    "label",
    "n_frames",
]


def build_manifest(config: Config) -> pd.DataFrame:
    """Scan the class directories and return a manifest DataFrame."""
    root = Path(config.data.root)
    rows: list[dict] = []

    for label, spec in enumerate(config.classes):
        class_dir = root / spec.directory
        if not class_dir.is_dir():
            logger.warning("Missing class directory: %s", class_dir)
            continue

        files = sorted(class_dir.glob("*.skeleton"))
        if config.data.max_samples_per_class is not None:
            files = _cap_across_subjects(
                files,
                config.data.max_samples_per_class,
                seed=config.split.seed,
            )

        for path in files:
            try:
                n_frames = count_frames(path)
                subject = extract_subject_id(path)
                action = extract_action_code(path)
            except (ValueError, OSError) as exc:
                logger.warning("Skipping %s: %s", path, exc)
                continue
            if n_frames < config.data.min_frames:
                continue
            rows.append(
                {
                    "path": str(path),
                    "subject": subject,
                    "action": action,
                    "class_name": spec.name,
                    "label": label,
                    "n_frames": n_frames,
                }
            )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _cap_across_subjects(
    files: list[Path], max_total: int, seed: int = 0
) -> list[Path]:
    """Cap the number of files per class while keeping every subject.

    A naive ``files[:max_total]`` slice keeps only the first subjects
    alphabetically, which silently drops most subjects and breaks the
    subject-wise split. Instead each subject contributes a proportional,
    seeded-random share so the capped class still spans all subjects.
    """
    if len(files) <= max_total:
        return files

    rng = np.random.default_rng(seed)
    by_subject: dict[str, list[Path]] = {}
    for path in files:
        by_subject.setdefault(extract_subject_id(path), []).append(path)

    subjects = sorted(by_subject)
    total = len(files)
    # Proportional allocation with a largest-remainder fill to hit max_total.
    quotas = {s: len(by_subject[s]) * max_total / total for s in subjects}
    counts = {s: int(q) for s, q in quotas.items()}
    remaining = max_total - sum(counts.values())
    for s in sorted(
        subjects, key=lambda s: quotas[s] - int(quotas[s]), reverse=True
    )[:remaining]:
        counts[s] += 1

    out: list[Path] = []
    for s in subjects:
        if counts[s] <= 0:
            continue
        keep = rng.choice(len(by_subject[s]), counts[s], replace=False)
        out.extend(by_subject[s][i] for i in keep)
    return out


def save_manifest(manifest: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    return path


def load_manifest(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
