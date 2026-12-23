"""Settings that must be known before the rest of the package is imported.

Two things are chosen when the program starts: the number of bending segments N, and
the kind of actuation lines, push-pull lines or cables (which can only pull). Without
options the program asks for both in the console (ask_segments and ask_lines, below);
Enter keeps the default. Or give them on the command line, which skips the questions:

    python -m snake --segments 4 --lines cables

Tools and tests read them from the environment variables SNAKE_SEGMENTS and SNAKE_LINES
instead. Several module-level tables (limits, line map, model) are built from these
when they are imported, so neither can change while the program runs.
"""
import argparse
import os

MIN_SEGMENTS, MAX_SEGMENTS, DEFAULT_SEGMENTS = 2, 6, 6
ENV = "SNAKE_SEGMENTS"
LINE_KINDS = ("push-pull", "cables")
DEFAULT_LINES = "push-pull"
ENV_LINES = "SNAKE_LINES"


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


def _check_lines(kind, source):
    kind = str(kind).strip().lower()
    if kind not in LINE_KINDS:
        raise SystemExit(f"{source}: the lines must be {' or '.join(LINE_KINDS)}")
    return kind


def lines_from_args(argv, ask=False):
    """The kind of lines, like segments_from_args: --lines, then SNAKE_LINES, then the
    question if ask is true, then the default."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--lines", default=None)
    kind = p.parse_known_args(argv)[0].lines
    if kind is not None:
        return _check_lines(kind, "--lines")
    if ask and ENV_LINES not in os.environ and not {"-h", "--help"} & set(argv):
        return ask_lines()
    return __getattr__("LINES")


def ask_lines(read=input, say=print):
    """The second question at start-up. 1 or p for push-pull lines, 2 or c for cables."""
    question = "Actuation lines: 1 push-pull, 2 cables (Enter for push-pull): "
    while True:
        try:
            text = read(question).strip().lower()
        except EOFError:
            return DEFAULT_LINES
        except KeyboardInterrupt:
            raise SystemExit(1) from None
        if not text:
            return DEFAULT_LINES
        for number, kind in enumerate(LINE_KINDS, 1):
            if text in (str(number), kind, kind[0], kind.replace("-", "")):
                return kind
        say("Please type 1 for push-pull lines or 2 for cables, or press Enter.")


def __getattr__(name):
    """SEGMENTS and LINES are read from the environment when they are first asked for,
    after __main__ has had the chance to set them from the command line."""
    if name == "SEGMENTS":
        return _check(os.environ.get(ENV, DEFAULT_SEGMENTS), ENV)
    if name == "LINES":
        return _check_lines(os.environ.get(ENV_LINES, DEFAULT_LINES), ENV_LINES)
    if name == "CABLES":
        return __getattr__("LINES") == "cables"
    raise AttributeError(name)
