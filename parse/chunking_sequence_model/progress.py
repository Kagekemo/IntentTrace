"""Terminal progress on stderr, with an isolated CLI-wide display policy."""

from contextlib import contextmanager
from contextvars import ContextVar
import sys

_MODE = ContextVar("chunking_progress_mode", default="auto")


@contextmanager
def progress_mode(mode="auto"):
    if mode not in {"auto", "on", "off"}:
        raise ValueError("progress mode must be auto, on or off")
    token = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)


def progress(iterable=None, *, total=None, desc, unit="prompt", position=0, leave=True):
    from tqdm import tqdm

    mode = _MODE.get()
    enabled = mode == "on" or (mode == "auto" and sys.stderr.isatty())
    return tqdm(iterable, total=total, desc=desc, unit=unit, position=position,
                leave=leave, file=sys.stderr, disable=not enabled,
                dynamic_ncols=True, mininterval=0.2)


def log_message(message):
    """Keep epoch JSON lines on stdout without colliding with active bars."""
    from tqdm import tqdm

    tqdm.write(message, file=sys.stdout)
    sys.stdout.flush()
