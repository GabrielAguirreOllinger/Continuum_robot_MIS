"""Settings that must be known before the rest of the package is imported.

The number of bending segments N is chosen when the program starts. Without an option
the program asks for it in the console (ask_segments, below); Enter keeps the default.
Or give it on the command line, which skips the question:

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


def segments_from_args(argv, ask=False):
    """N from a command line, so that it can be set before the package is imported.
    Without --segments: from SNAKE_SEGMENTS if that is set; otherwise asked for in the
    console if ask is true (and not for --help); otherwise the default. Other options
    are left alone."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--segments", default=None)
    n = p.parse_known_args(argv)[0].segments
    if n is not None:
        return _check(n, "--segments")
    if ask and ENV not in os.environ and not {"-h", "--help"} & set(argv):
        return ask_segments()
    return __getattr__("SEGMENTS")


def ask_segments(read=input, say=print):
    """The question at start-up. Asks again after an answer that is not 2 to 6."""
    question = (f"Number of bending segments, {MIN_SEGMENTS} to {MAX_SEGMENTS} "
                f"(Enter for {DEFAULT_SEGMENTS}): ")
    while True:
        try:
            text = read(question).strip()
        except EOFError:                  # no console to answer in
            return DEFAULT_SEGMENTS
        except KeyboardInterrupt:
            raise SystemExit(1) from None
        if not text:
            return DEFAULT_SEGMENTS
        if text.isdigit() and MIN_SEGMENTS <= int(text) <= MAX_SEGMENTS:
            return int(text)
        say(f"Please type a whole number from {MIN_SEGMENTS} to {MAX_SEGMENTS}, "
            "or press Enter.")


def __getattr__(name):
    """SEGMENTS is read from the environment when it is first asked for, after
    __main__ has had the chance to set it from the command line."""
    if name == "SEGMENTS":
        return _check(os.environ.get(ENV, DEFAULT_SEGMENTS), ENV)
    raise AttributeError(name)
