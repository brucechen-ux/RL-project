"""Command-line boundary for the Phase 1 synchronous GRPO baseline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from flowrl.runtime.sync_separated_trainer import (
    RemoteVerificationRequired,
    RuntimeCompatibilityError,
    SyncSeparatedTrainerAdapter,
)

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "phase1_mbpp_sync_4x4.yaml"
)


class ConfigurationError(ValueError):
    """Raised when required local artifacts are not configured."""


def _existing_path(value: str | None, *, label: str, option: str, env: str) -> Path:
    if not value:
        raise ConfigurationError(
            f"{label} path is not configured. Pass {option} or set {env}. "
            "Automatic downloads are disabled."
        )

    path = Path(value).expanduser()
    if not path.exists():
        raise ConfigurationError(
            f"{label} path does not exist: {path}. Automatic downloads are "
            "disabled."
        )
    return path.resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the Phase 1 synchronous GRPO launch boundary."
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("FLOWRL_CONFIG", str(DEFAULT_CONFIG)),
        help="FlowRL intent YAML (default: packaged Phase 1 config).",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("FLOWRL_MODEL_PATH"),
        help="Existing local Qwen2.5-Coder-7B-Instruct path.",
    )
    parser.add_argument(
        "--data-path",
        default=os.environ.get("FLOWRL_MBPP_PATH"),
        help="Existing local MBPP artifact path.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate paths and locked runtime, then stop before veRL launch.",
    )
    return parser


def _adapter_from_args(args: argparse.Namespace) -> SyncSeparatedTrainerAdapter:
    config_path = _existing_path(
        args.config,
        label="Config",
        option="--config",
        env="FLOWRL_CONFIG",
    )
    model_path = _existing_path(
        args.model_path,
        label="Model",
        option="--model-path",
        env="FLOWRL_MODEL_PATH",
    )
    data_path = _existing_path(
        args.data_path,
        label="MBPP data",
        option="--data-path",
        env="FLOWRL_MBPP_PATH",
    )
    return SyncSeparatedTrainerAdapter(
        config_path=config_path,
        model_path=model_path,
        data_path=data_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        adapter = _adapter_from_args(args)
        report = adapter.validate_runtime()
        print(report.render())
        if args.validate_only:
            return 0
        adapter.run()
    except (ConfigurationError, RuntimeCompatibilityError, RemoteVerificationRequired) as exc:
        print(f"flowrl-sync-grpo: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
