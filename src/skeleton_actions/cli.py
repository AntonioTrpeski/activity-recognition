"""Command-line interface for the skeleton action benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config
from .logging_utils import setup_logging


def cmd_info(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    print(json.dumps(config.to_dict(), indent=2))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    from .data.manifest import build_manifest, save_manifest

    config = Config.load(args.config)
    manifest = build_manifest(config)
    out = Path(args.out or Path(config.output.dir) / "manifest.csv")
    save_manifest(manifest, out)
    print(f"Wrote {len(manifest)} rows to {out}")
    print(manifest.groupby("class_name").size().to_string())
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    raise NotImplementedError(
        "Feature extraction is the next step. The structure is in "
        "src/skeleton_actions/features/."
    )


def cmd_train(args: argparse.Namespace) -> int:
    raise NotImplementedError(
        "Training is the next step. The structure is in "
        "src/skeleton_actions/models/."
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    raise NotImplementedError(
        "Evaluation is the next step. The structure is in "
        "src/skeleton_actions/evaluation/."
    )


def cmd_compare(args: argparse.Namespace) -> int:
    raise NotImplementedError(
        "The full comparison is the next step. It will run the graph-feature "
        "classifier and the raw-coordinate CNN on the same subject split."
    )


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
