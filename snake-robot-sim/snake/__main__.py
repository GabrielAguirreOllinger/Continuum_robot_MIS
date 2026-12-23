"""Run: python -m snake [--segments N] [--lines push-pull|cables] [other options]

Without --segments and --lines, the program asks for them in the console."""
import os
import sys

from .config import ENV, ENV_LINES, lines_from_args, segments_from_args

# N and the kind of lines shape tables that are built when the rest of the package is
# imported, so set them first.
# The question is asked only when someone can answer it, in a console
interactive = sys.stdin is not None and sys.stdin.isatty()
os.environ[ENV] = str(segments_from_args(sys.argv[1:], ask=interactive))
os.environ[ENV_LINES] = lines_from_args(sys.argv[1:], ask=interactive)

from .app import main  # noqa: E402

main()
