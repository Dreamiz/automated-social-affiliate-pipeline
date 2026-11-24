#!/usr/bin/env python
"""Django entry point for the dashboard and affiliate application."""

from __future__ import annotations

import os
import sys


# Windows Task Scheduler and redirected PowerShell frequently default to
# cp1252.  Django management commands log Vietnamese operational messages, so
# force a safe UTF-8 stream before command dispatch.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "affiliate_platform.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
