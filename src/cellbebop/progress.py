"""Optional progress reporting for the slow steps of the analysis."""
from __future__ import annotations

import sys

from tqdm import tqdm


def progress_bar(iterable, verbose: bool, desc: str, total: int | None = None, unit: str = "it"):
    """Wrap ``iterable`` in a tqdm progress bar if ``verbose``; otherwise return it unchanged.

    The bar is written to standard output, so it stays in order with printed messages.
    """
    if not verbose:
        return iterable
    return tqdm(iterable, desc=desc, total=total, unit=unit, file=sys.stdout)


def report(message: str, verbose: bool) -> None:
    """Print ``message`` if ``verbose``."""
    if verbose:
        print(message, flush=True)
