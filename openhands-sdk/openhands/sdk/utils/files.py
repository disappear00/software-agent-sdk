import os
import tempfile
import time
from pathlib import Path
from typing import Final


# Suffix that marks a file as still being written. ``atomic_write_text`` writes
# to ``.<name>.<random>.tmp`` next to ``path`` and then renames it to ``<name>``.
_TEMP_SUFFIX: Final[str] = ".tmp"
_WINDOWS_REPLACE_ERRORS: Final[frozenset[int]] = frozenset({5, 32, 33})
_WINDOWS_REPLACE_RETRY_DELAYS: Final[tuple[float, ...]] = (
    0.01,
    0.02,
    0.04,
    0.08,
    0.16,
    0.32,
    0.64,
)


def _replace_with_retry(source: Path, destination: Path) -> None:
    # Windows readers/scanners may briefly deny delete-sharing on the target.
    # Retry only that atomic replacement, using the same fully written temp file.
    # True permissions/disk errors still surface; never unlink the destination.
    delays = iter(_WINDOWS_REPLACE_RETRY_DELAYS)
    while True:
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if os.name != "nt" or error.winerror not in _WINDOWS_REPLACE_ERRORS:
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            time.sleep(delay)


def is_temp_file(path: Path) -> bool:
    """Return True if ``path`` is named like a file that is still being written.

    That is any ``*.tmp`` name: ``atomic_write_text``'s temp files, and those of
    other writers that use the same suffix for a file they rename into place.
    """
    return path.suffix == _TEMP_SUFFIX


def atomic_write_text(path: Path, value: str, mode: int = 0o600) -> None:
    """Atomically write text, tolerating brief Windows replacement denials.

    The synced temporary file is reused during bounded retries. Persistent
    failures preserve the destination and propagate to the caller.
    """
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=_TEMP_SUFFIX, dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        fchmod = getattr(os, "fchmod", None)
        if fchmod is None:
            os.chmod(temporary_path, mode)
        else:
            fchmod(fd, mode)
        file = os.fdopen(fd, "w", encoding="utf-8")
        fd = -1
        with file:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
        _replace_with_retry(temporary_path, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    if os.name == "posix":
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
