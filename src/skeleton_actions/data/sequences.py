"""Load skeleton sequences from a manifest, with caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..logging_utils import get_logger
from .preprocess import normalize_sequence, pad_or_truncate
from .skeleton import parse_skeleton_file

logger = get_logger(__name__)


def load_sequences(
    manifest: pd.DataFrame,
    config: Config,
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Parse, pad, and normalize every sequence in the manifest.

    The result is cached as a compressed ``.npz`` when ``cache_path`` is given.
    """
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached sequences from %s", cache_path)
        with np.load(cache_path, allow_pickle=False) as bundle:
            return bundle["sequences"]

    sequences = []
    for path in manifest["path"]:
        sequence = parse_skeleton_file(path)
        sequence = pad_or_truncate(sequence, config.data.sequence_length)
        sequence = normalize_sequence(sequence)
        sequences.append(sequence)

    array = np.stack(sequences, axis=0).astype(np.float32)
    if cache_path is not None:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, sequences=array)
        logger.info("Cached %d sequences to %s", len(array), path)
    return array
