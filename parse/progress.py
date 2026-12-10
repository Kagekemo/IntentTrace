"""CLI-scoped terminal progress; library callers stay quiet by default."""

from contextlib import contextmanager
from contextvars import ContextVar
import sys


_MODE = ContextVar("uot_progress_mode", default="off")


def add_progress_arguments(parser):
    parser.add_argument(
        "--progress",
        choices=["auto", "on", "off"],
        default="auto",
        help="Progress bars on stderr: auto enables them in a terminal (default).",
    )
    parser.add_argument(
        "--no-progress", dest="progress", action="store_const", const="off",
        help="Disable progress bars (same as --progress off).",
    )


@contextmanager
def progress_mode(mode="auto"):
    if mode not in {"auto", "on", "off"}:
        raise ValueError("progress mode must be auto, on or off")
    token = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)


def progress(iterable=None, *, total=None, initial=0, desc, unit="prompt"):
    from tqdm import tqdm

    mode = _MODE.get()
    enabled = mode == "on" or (mode == "auto" and sys.stderr.isatty())
    return tqdm(
        iterable, total=total, initial=initial, desc=desc, unit=unit,
        file=sys.stderr, disable=not enabled, dynamic_ncols=True, mininterval=0.2,
    )
