"""``python -m bmodel_tools`` entry point."""

from .cli import main

if __name__ == "__main__":  # pragma: no cover - exercised through subprocess smoke tests
    raise SystemExit(main())
