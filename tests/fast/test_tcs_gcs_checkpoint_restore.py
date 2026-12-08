"""Exercise streamed checkpoint verification, including hidden metadata and corruption."""

import hashlib
import io
import tarfile

import pytest

from experiments.tcs_async_rl.gcs_checkpoint_backup import verify_restore


def checkpoint_tar():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, data in [("iter_0000022/.metadata", b"checkpoint layout"),
                           ("iter_0000022/__0_0.distcp", bytes(range(256)) * 100),
                           ("latest_checkpointed_iteration.txt", b"22")]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return stream.getvalue()


def test_restore_checks_hidden_metadata_and_all_trailing_bytes():
    data = checkpoint_tar()
    result = verify_restore(io.BytesIO(data), hashlib.sha256(data).hexdigest())
    assert result["restored_file_count"] == 3
    assert result["tar_bytes"] == len(data)
    assert result["files"]["iter_0000022/.metadata"]["sha256"] == hashlib.sha256(b"checkpoint layout").hexdigest()
    changed = bytearray(data)
    changed[-1] = 1
    with pytest.raises(ValueError, match="SHA-256"):
        verify_restore(io.BytesIO(changed), hashlib.sha256(data).hexdigest())


def test_restore_rejects_unsafe_members_even_with_matching_tar_checksum():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        member = tarfile.TarInfo("../escape")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    data = stream.getvalue()
    with pytest.raises(ValueError, match="unsafe"):
        verify_restore(io.BytesIO(data), hashlib.sha256(data).hexdigest())
