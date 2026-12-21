"""Run: python -m snake [--segments N] [other options]

Without --segments, the program asks for the number of segments in the console."""
import os
import sys

from .config import ENV, segments_from_args

# N sizes tables that are built when the rest of the package is imported, so set it first.
# The question is asked only when someone can answer it, in a console
interactive = sys.stdin is not None and sys.stdin.isatty()
os.environ[ENV] = str(segments_from_args(sys.argv[1:], ask=interactive))

from .app import main  # noqa: E402

main()
