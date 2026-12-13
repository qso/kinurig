"""Isolated long-running jobs. The arguments never include prompts or credentials."""

import sys

from ..engine.config import isolate_credentials
from .production import execute

if __name__ == "__main__":
    isolate_credentials()
    try:
        execute(*sys.argv[1:])
    except Exception:
        sys.exit(1)
