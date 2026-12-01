#!/usr/bin/env python3
"""Shared command-line handling for separately retained research materials."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional


ENVIRONMENT_VARIABLE = "THESIS_LIBRARY_ROOT"


def add_library_root_argument(parser: argparse.ArgumentParser) -> None:
    """Add a portable retained-materials argument to ``parser``."""

    configured = os.environ.get(ENVIRONMENT_VARIABLE)
    default = Path(configured).expanduser() if configured else None
    parser.add_argument(
        "--library-root",
        type=Path,
        default=default,
        help=(
            "Path to the separately retained research materials. "
            f"May also be set with {ENVIRONMENT_VARIABLE}."
        ),
    )


def resolve_library_root(
    parser: argparse.ArgumentParser, value: Optional[Path]
) -> Path:
    """Validate and return the configured retained-materials path."""

    if value is None:
        parser.error(
            "the retained research materials are required; pass --library-root "
            f"or set {ENVIRONMENT_VARIABLE}"
        )
    root = value.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"retained-materials directory does not exist: {root}")
    return root
