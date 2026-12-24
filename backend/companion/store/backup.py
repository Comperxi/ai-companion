"""A copy of the database once a day, the last few days kept (spec 6.5 and 9.1).

To restore: close the app, then copy the chosen file over companion.db in the data folder (delete
companion.db-wal and companion.db-shm first). Backups still hold things deleted after they were made, until
they age out.
"""
from __future__ import annotations

from pathlib import Path

from .db import Store

PREFIX = "companion-auto-"
KEEP = 7


def daily_backup(store: Store, folder: Path, keep: int = KEEP) -> Path | None:
    """Make today's backup if there is none yet and drop the oldest. Returns the new file, if one was made."""
    target = folder / f"{PREFIX}{store.now():%Y%m%d}.db"
    if target.exists():
        return None
    store.backup(target)
    for old in sorted(folder.glob(f"{PREFIX}*.db"))[:-keep]:
        old.unlink(missing_ok=True)
    return target
