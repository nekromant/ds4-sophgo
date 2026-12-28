#!/usr/bin/env python3
"""Thin console-script wrapper for the distribution publisher."""

from __future__ import annotations

from bmodel_tools.distribution.publish import main

if __name__ == "__main__":
    raise SystemExit(main())
