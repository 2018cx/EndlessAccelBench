"""Allow `python -m eab`."""

from eab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
