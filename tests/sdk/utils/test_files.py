import errno
import os
import stat
import time
from pathlib import Path

import pytest

from openhands.sdk.io.local import LocalFileStore
from openhands.sdk.utils import files
from openhands.sdk.utils.files import atomic_write_text, is_temp_file


class _WindowsReplaceError(OSError):
    def __init__(self, code: int):
        super().__init__(errno.EACCES, "Synthetic Windows replace failure")
        self.winerror = code


@pytest.mark.parametrize("code", [5, 32, 33])
@pytest.mark.skipif(os.name != "nt", reason="Requires Windows error metadata")
def test_atomic_write_retries_windows_replace_denials_without_rewriting_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    path = tmp_path / "base_state.json"
    path.write_text("original", encoding="utf-8")
    new_text = "完整合成状态" * 30000
    real_replace = os.replace
    attempts: list[Path] = []
    waits: list[float] = []

    def briefly_blocked_replace(src, dst):
        attempts.append(Path(src))
        assert Path(src).read_text(encoding="utf-8") == new_text
        assert path.read_text(encoding="utf-8") == "original"
        if len(attempts) < 3:
            raise _WindowsReplaceError(code)
        real_replace(src, dst)

    monkeypatch.setattr(files.os, "replace", briefly_blocked_replace)
    monkeypatch.setattr(time, "sleep", waits.append)
    atomic_write_text(path, new_text)
    assert path.read_text(encoding="utf-8") == new_text
    assert len(attempts) == 3 and len(set(attempts)) == 1
    assert len(waits) == 2 and 0 < sum(waits) < 2
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "Real permission denial"),
        _WindowsReplaceError(112),
    ],
)
def test_atomic_write_does_not_retry_unrelated_permission_or_disk_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError,
) -> None:
    path = tmp_path / "base_state.json"
    path.write_text("original", encoding="utf-8")
    attempts = 0
    waits: list[float] = []

    def denied_replace(src, dst):
        nonlocal attempts
        attempts += 1
        raise error

    monkeypatch.setattr(files.os, "replace", denied_replace)
    monkeypatch.setattr(time, "sleep", waits.append)
    with pytest.raises(OSError) as caught:
        atomic_write_text(path, "not committed")
    assert caught.value is error and attempts == 1
    assert waits == []
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_local_store_recovers_after_a_real_windows_reader_releases_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name != "nt":
        pytest.skip("Requires Windows delete-sharing semantics")
    store = LocalFileStore(str(tmp_path))
    store.write("base_state.json", "original")
    path = tmp_path / "base_state.json"
    reader = path.open(encoding="utf-8")
    real_replace = os.replace
    denials: list[int] = []

    def release_reader_after_actual_denial(src, dst):
        try:
            real_replace(src, dst)
        except OSError as error:
            if os.name != "nt":
                raise
            denials.append(error.winerror)
            assert store.read("base_state.json") == "original"
            reader.close()
            raise

    monkeypatch.setattr(files.os, "replace", release_reader_after_actual_denial)
    try:
        store.write("base_state.json", "完整的新状态")
        assert len(denials) == 1 and denials[0] in (5, 32, 33)
        assert (
            store.read("base_state.json")
            == path.read_text(encoding="utf-8")
            == "完整的新状态"
        )
        assert list(tmp_path.iterdir()) == [path]
    finally:
        reader.close()


@pytest.mark.timeout(5)
def test_persistent_windows_lock_keeps_original_data_and_cleans_temporary_files(
    tmp_path: Path,
) -> None:
    if os.name != "nt":
        pytest.skip("Requires Windows delete-sharing semantics")
    path = tmp_path / "base_state.json"
    path.write_text("original", encoding="utf-8")
    with path.open(encoding="utf-8") as reader:
        with pytest.raises(OSError) as error:
            atomic_write_text(path, "not committed")
        assert error.value.winerror in (5, 32, 33)
        assert reader.read() == "original"
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="Requires directory fsync")
def test_atomic_write_text_syncs_directory_after_replacing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "event-00000-abc.json"
    path.write_text("old")
    synced: list[str] = []
    real_fsync = os.fsync

    def record_fsync(fd: int) -> None:
        descriptor = os.fstat(fd)
        if stat.S_ISDIR(descriptor.st_mode):
            assert os.path.samestat(descriptor, tmp_path.stat())
            assert path.read_text() == "new"
            synced.append("directory")
        else:
            assert path.read_text() == "old"
            synced.append("file")
        real_fsync(fd)

    monkeypatch.setattr(files.os, "fsync", record_fsync)

    atomic_write_text(path, "new")

    assert synced == ["file", "directory"]


def test_atomic_write_text_temp_file_is_marked_as_a_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_paths: list[Path] = []
    real_replace = os.replace

    def recording_replace(src, dst):
        temp_paths.append(Path(src))
        real_replace(src, dst)

    monkeypatch.setattr(files.os, "replace", recording_replace)

    names = ("base_state.json", "event-00000-abc.json", ".eventlog-len-3.marker")
    for name in names:
        atomic_write_text(tmp_path / name, "{}")

    assert [path.parent for path in temp_paths] == [tmp_path] * len(names)
    for name, temp_path in zip(names, temp_paths, strict=True):
        assert temp_path.name.startswith(f".{name}.")
        assert temp_path.name.endswith(".tmp")
        assert is_temp_file(temp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(names)


@pytest.mark.parametrize(
    "name",
    [
        ".base_state.json.4867ztqe.tmp",
        "..eventlog-len-3.marker.k2_9xq0z.tmp",
        "owner_lease.tmp",
    ],
)
def test_is_temp_file_matches_tmp_names(name: str) -> None:
    assert is_temp_file(Path(name))


@pytest.mark.parametrize(
    "name",
    [
        "base_state.json",
        "meta.json",
        "event-00000-0123abcd-4567-89ef.json",
        "owner_lease.json",
        ".owner_lease.lock",
        ".eventlog.lock",
        ".eventlog-len-12.marker",
        ".hidden",
        # Ordinary dotfiles, which a pattern for mkstemp's random part matched.
        ".env.template",
        ".cache.metadata",
    ],
)
def test_is_temp_file_ignores_other_names(name: str) -> None:
    assert not is_temp_file(Path(name))
