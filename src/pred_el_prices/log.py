"""Package logging setup (dynamic stdout stream so pytest capsys and CI both capture it)."""

from __future__ import annotations

import logging
import sys


class _DynamicStdoutHandler(logging.StreamHandler):
    """StreamHandler that resolves sys.stdout on every emit (plays nicely with capsys)."""

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:
        pass


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the package root, configuring stdout output once."""
    root = logging.getLogger("pred_el_prices")
    if not root.handlers:
        handler = _DynamicStdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logging.getLogger(name)
