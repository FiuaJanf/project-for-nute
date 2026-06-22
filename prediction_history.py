"""In-memory prediction history tracker shared across demo app pages."""

from __future__ import annotations

import csv
import io
from typing import Any


class HistoryTracker:
    """Simple in-memory prediction history with CSV export.

    Keeps records in insertion order.  Oldest records are dropped when
    *max_records* is exceeded so the list never grows unbounded.
    """

    def __init__(self, max_records: int = 200) -> None:
        self._records: list[dict[str, Any]] = []
        self._max = max_records

    def add(self, record: dict[str, Any]) -> None:
        """Append *record* and trim if over the limit."""
        self._records.append(record)
        if len(self._records) > self._max:
            self._records.pop(0)

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return a shallow copy of all stored records."""
        return list(self._records)

    def clear(self) -> None:
        """Remove all records."""
        self._records.clear()

    def to_csv(self) -> str:
        """Render all records as CSV (header + rows).  Returns empty string when empty."""
        if not self._records:
            return ""
        fieldnames = list(self._records[0].keys())
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(self._records)
        return output.getvalue()
