"""Scoped import-time logging containment for opt-in diagnostics only."""

from __future__ import annotations

import contextlib
import functools
import logging
from pathlib import Path


@contextlib.contextmanager
def contained_robosuite_logging(root):
    """Redirect the pinned legacy log; reject other external file log destinations."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    original = logging.FileHandler.__init__
    redirected = []

    @functools.wraps(original)
    def contained_init(self, filename, *args, **kwargs):
        destination = Path(filename).resolve()
        if destination == Path("/tmp/robosuite.log"):
            destination = root / "robosuite-import.log"
            redirected.append(str(destination))
        if not destination.is_relative_to(root):
            raise ValueError(f"External import-time file log refused: {destination}")
        return original(self, destination, *args, **kwargs)

    logging.FileHandler.__init__ = contained_init
    try:
        yield redirected
    finally:
        if logging.FileHandler.__init__ is not contained_init:
            raise ValueError("Import logging hook ownership changed")
        logging.FileHandler.__init__ = original


def validate_loaded_robosuite_logger(root):
    root = Path(root).resolve()
    for handler in logging.getLogger("robosuite_logs").handlers:
        if isinstance(handler, logging.FileHandler):
            if not Path(handler.baseFilename).resolve().is_relative_to(root):
                raise ValueError("Previously loaded robosuite logger is outside diagnostic root")
