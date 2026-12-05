"""Module entrypoint for ``python -m bondengine``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Lazily dispatch to the CLI entrypoint once implemented."""
    try:
        from bondengine.api.cli import main as cli_main
    except ImportError as exc:
        sys.stderr.write(f"CLI module not yet available: {exc}\n")
        return 2
    return int(cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
