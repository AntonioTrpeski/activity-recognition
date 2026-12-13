"""Command-line interface for the skeleton action benchmark."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .config import Config
from .data.manifest import build_manifest, load_manifest, save_manifest
from .data.sequences import load_sequences
from .evaluation.cross_validate import (
    _metrics_dict,
    evaluate_raw_cnn,
)
from .features.baseline_features import extract_baseline_features
from .features.graph import bone_adjacency
from .features.graph_features import extract_graph_features
from .logging_utils import setup_logging
from .models.classical import build_classifier
from .models.raw_cnn import RawCNN, predict_raw_cnn, train_raw_cnn
from .splits.subject import subject_split


def _load_manifest(config: Config) -> pd.DataFrame:
    path = Path(config.output.dir) / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {path}. Run 'manifest' first."
        )
    return load_manifest(path)


def _load_or_build_sequences(config: Config, manifest: pd.DataFrame) -> np.ndarray:
    cache = Path(config.output.dir) / "sequences.npz"
    return load_sequences(manifest, config, cache_path=cache)


def _features_cache_path(config: Config) -> Path:
    key = json.dumps(dataclasses.asdict(config.features), sort_keys=True) + str(
        config.data.sequence_length
    )
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    return Path(config.output.dir) / f"features_{digest}.npz"


def _load_or_build_features(
    config: Config, manifest: pd.DataFrame, sequences: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cache = _features_cache_path(config)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as bundle:
            return bundle["graph"], bundle["baseline"]

    adjacency = bone_adjacency()
    graph = np.stack(
        [extract_graph_features(s, adjacency, config.features) for s in sequences]
    )
    baseline = np.stack(
        [extract_baseline_features(s, config.features) for s in sequences]
    )
    np.savez_compressed(cache, graph=graph, baseline=baseline)
    return graph, baseline


def cmd_info(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    print(json.dumps(config.to_dict(), indent=2))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    manifest = build_manifest(config)
    out = Path(args.out or Path(config.output.dir) / "manifest.csv")
    save_manifest(manifest, out)
    print(f"Wrote {len(manifest)} rows to {out}")
    print(manifest.groupby("class_name").size().to_string())
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    manifest = _load_manifest(config)
    sequences = _load_or_build_sequences(config, manifest)
    graph, baseline = _load_or_build_features(config, manifest, sequences)
    print(f"Graph features: {graph.shape}")
    print(f"Baseline features: {baseline.shape}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    manifest = _load_manifest(config)
    sequences = _load_or_build_sequences(config, manifest)
    labels = manifest["label"].to_numpy()
    split = subject_split(
        manifest,
        config.split.test_fraction,
        config.split.val_fraction,
        config.split.seed,
    )
    kind = args.model or config.model.kind
    out = Path(config.output.dir)

    if kind == "raw_cnn":
        model = train_raw_cnn(
            sequences[split.train],
            labels[split.train],
            sequences[split.val],
            labels[split.val],
            config,
            seed=config.split.seed,
        )
        torch.save(model.state_dict(), out / "model_raw_cnn.pt")
    else:
        graph, _ = _load_or_build_features(config, manifest, sequences)
        model = build_classifier(kind, config.split.seed)
        model.fit(graph[split.train], labels[split.train])
        joblib.dump(model, out / f"model_{kind}.joblib")

    print(f"Saved model to {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    manifest = _load_manifest(config)
    sequences = _load_or_build_sequences(config, manifest)
    labels = manifest["label"].to_numpy()
    split = subject_split(
        manifest,
        config.split.test_fraction,
        config.split.val_fraction,
        config.split.seed,
    )
    kind = args.model or config.model.kind
    out = Path(config.output.dir)

    if kind == "raw_cnn":
        model = RawCNN(
            n_channels=3,
            hidden=config.model.hidden,
            dropout=config.model.dropout,
        )
        model.load_state_dict(
            torch.load(out / "model_raw_cnn.pt", map_location="cpu")
        )
        result = evaluate_raw_cnn(
            model,
            sequences,
            labels,
            manifest,
            split,
            config.evaluation.n_bootstrap,
            config.split.seed,
        )
    else:
        graph, _ = _load_or_build_features(config, manifest, sequences)
        model = joblib.load(out / f"model_{kind}.joblib")
        y_pred = model.predict(graph[split.test])
        result = _metrics_dict(
            labels[split.test],
            y_pred,
            manifest,
            split,
            config.evaluation.n_bootstrap,
            config.split.seed,
        )

    print(json.dumps(result, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    manifest = _load_manifest(config)
    sequences = _load_or_build_sequences(config, manifest)
    labels = manifest["label"].to_numpy()
    split = subject_split(
        manifest,
        config.split.test_fraction,
        config.split.val_fraction,
        config.split.seed,
    )
    graph, baseline = _load_or_build_features(config, manifest, sequences)

    # Feature computation time on the test subjects (the on-chip cost). The
    # arrays are discarded; only the wall-clock time is reported.
    adjacency = bone_adjacency()
    t0 = time.perf_counter()
    _test_graph = np.stack(
        [
            extract_graph_features(s, adjacency, config.features)
            for s in sequences[split.test]
        ]
    )
    graph_feature_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    _test_baseline = np.stack(
        [extract_baseline_features(s, config.features) for s in sequences[split.test]]
    )
    baseline_feature_time = time.perf_counter() - t0

    rows = []
    for kind in ["centroid", "logreg", "svm", "rf"]:
        for name, features, feature_time in [
            ("graph", graph, graph_feature_time),
            ("baseline", baseline, baseline_feature_time),
        ]:
            model = build_classifier(kind, config.split.seed)
            model.fit(features[split.train], labels[split.train])
            t0 = time.perf_counter()
            y_pred = np.asarray(model.predict(features[split.test]))
            inference_time = time.perf_counter() - t0
            result = _metrics_dict(
                labels[split.test],
                y_pred,
                manifest,
                split,
                config.evaluation.n_bootstrap,
                config.split.seed,
            )
            rows.append(
                {
                    "method": f"{name}_{kind}",
                    "macro_f1": result["macro_f1"],
                    "ci_low": result["macro_f1_ci"][0],
                    "ci_high": result["macro_f1_ci"][1],
                    "accuracy": result["accuracy"],
                    "feature_time_s": feature_time,
                    "train_time_s": float("nan"),
                    "inference_time_s": inference_time,
                }
            )

    # The CNN is stochastic; report the mean over several seeds and the
    # subject-bootstrap CI of the median-seed run.
    cnn_f1s: list[float] = []
    cnn_accs: list[float] = []
    cnn_cis: list[list[float]] = []
    cnn_train_times: list[float] = []
    cnn_infer_times: list[float] = []
    for seed in range(config.evaluation.cnn_seeds):
        t0 = time.perf_counter()
        model = train_raw_cnn(
            sequences[split.train],
            labels[split.train],
            sequences[split.val],
            labels[split.val],
            config,
            seed=config.split.seed + seed,
        )
        cnn_train_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        scores = predict_raw_cnn(model, sequences[split.test])
        cnn_infer_times.append(time.perf_counter() - t0)
        y_pred = (scores >= 0.5).astype(int)
        result = _metrics_dict(
            labels[split.test],
            y_pred,
            manifest,
            split,
            config.evaluation.n_bootstrap,
            config.split.seed + seed,
        )
        cnn_f1s.append(result["macro_f1"])
        cnn_accs.append(result["accuracy"])
        cnn_cis.append(result["macro_f1_ci"])
    median_idx = int(np.argsort(cnn_f1s)[len(cnn_f1s) // 2])
    rows.append(
        {
            "method": "raw_cnn",
            "macro_f1": float(np.mean(cnn_f1s)),
            "macro_f1_std": float(np.std(cnn_f1s)),
            "ci_low": cnn_cis[median_idx][0],
            "ci_high": cnn_cis[median_idx][1],
            "accuracy": float(np.mean(cnn_accs)),
            "feature_time_s": float("nan"),
            "train_time_s": float(np.mean(cnn_train_times)),
            "inference_time_s": float(np.mean(cnn_infer_times)),
        }
    )

    results = pd.DataFrame(rows)
    out = Path(config.output.dir)
    results.to_csv(out / "comparison.csv", index=False)
    json_out = results.to_json(orient="records", indent=2)
    assert json_out is not None
    (out / "comparison.json").write_text(json_out, encoding="utf-8")
    print(results.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skeleton-actions",
        description="Cross-subject skeleton action recognition.",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", required=True, help="Path to YAML config")

    p_info = sub.add_parser("info", help="Print the resolved config")
    add_common(p_info)
    p_info.set_defaults(func=cmd_info)

    p_manifest = sub.add_parser("manifest", help="Build the data manifest")
    add_common(p_manifest)
    p_manifest.add_argument("--out", default=None)
    p_manifest.set_defaults(func=cmd_manifest)

    p_features = sub.add_parser("features", help="Compute graph and baseline features")
    add_common(p_features)
    p_features.set_defaults(func=cmd_features)

    p_train = sub.add_parser("train", help="Train a model")
    add_common(p_train)
    p_train.add_argument("--model", default=None)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a trained model")
    add_common(p_eval)
    p_eval.add_argument("--model", default=None)
    p_eval.set_defaults(func=cmd_evaluate)

    p_compare = sub.add_parser("compare", help="Run the full comparison")
    add_common(p_compare)
    p_compare.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        logging.getLogger(__name__).error("%s", exc)
        if args.log_level.upper() == "DEBUG":
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
