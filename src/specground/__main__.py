"""Allow ``python -m specground`` to run the CLI."""

from .cli import main

raise SystemExit(main())
