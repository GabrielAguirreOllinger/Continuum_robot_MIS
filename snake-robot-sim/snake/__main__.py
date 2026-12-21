"""Run: python -m snake [--segments N] [other options]"""
import os
import sys

from .config import ENV, segments_from_args

# N sizes tables that are built when the rest of the package is imported, so set it first
os.environ[ENV] = str(segments_from_args(sys.argv[1:]))

from .app import main  # noqa: E402

main()
