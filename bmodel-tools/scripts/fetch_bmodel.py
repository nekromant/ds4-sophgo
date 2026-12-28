#!/usr/bin/env python3
"""Thin console-script wrapper for the distribution fetcher."""

from __future__ import annotations

from bmodel_tools.distribution.fetch import main

if __name__ == "__main__":
    raise SystemExit(main())
