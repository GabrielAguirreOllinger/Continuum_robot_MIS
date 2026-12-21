"""Settings that must be known before the rest of the package is imported.

The number of bending segments N is chosen when the program starts:

    python -m snake --segments 4

Tools and tests read it from the environment variable SNAKE_SEGMENTS instead.
Several module-level tables (limits, line map, model) are sized by N when they are
imported, so N cannot change while the program runs.
"""
import argparse
import os

MIN_SEGMENTS, MAX_SEGMENTS, DEFAULT_SEGMENTS = 2, 6, 6
ENV = "SNAKE_SEGMENTS"


def _check(n, source):
    try:
        n = int(n)
    except ValueError:
        n = None
    if n is None or not MIN_SEGMENTS <= n <= MAX_SEGMENTS:
        raise SystemExit(f"{source}: the number of segments must be "
                         f"{MIN_SEGMENTS} to {MAX_SEGMENTS}")
    return n


def segments_from_args(argv):
    """N from a command line, falling back on the environment and then the default, so
    that it can be set before the package is imported. Other options are left alone."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--segments", default=None)
    n = p.parse_known_args(argv)[0].segments
    return __getattr__("SEGMENTS") if n is None else _check(n, "--segments")


def __getattr__(name):
    """SEGMENTS is read from the environment when it is first asked for, after
    __main__ has had the chance to set it from the command line."""
    if name == "SEGMENTS":
        return _check(os.environ.get(ENV, DEFAULT_SEGMENTS), ENV)
    raise AttributeError(name)
