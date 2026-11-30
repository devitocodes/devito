import os
import stat
from contextlib import suppress
from functools import cache
from pathlib import Path
from tempfile import gettempdir, mkdtemp, mkstemp

from devito.logger import warning

__all__ = ['atomic_write', 'change_directory', 'make_tempdir']


class change_directory:
    """
    Context manager for changing the current working directory.

    Adapted from: ::

        https://stackoverflow.com/questions/431684/how-do-i-cd-in-python/
    """
    def __init__(self, newPath):
        self.newPath = os.path.expanduser(newPath)

    def __enter__(self):
        self.savedPath = os.getcwd()
        os.chdir(self.newPath)

    def __exit__(self, etype, value, traceback):
        os.chdir(self.savedPath)


def make_tempdir(prefix=None):
    """Create a temporary directory having a deterministic name. The directory
    is created within the default OS temporary directory.

    Since anyone can predict the name, the directory is only used if private
    to the current user. Otherwise, a fresh private directory is returned,
    which is reused for the lifetime of the process but not across runs."""
    if prefix is None:
        name = f'devito-uid{os.getuid()}'
    else:
        name = f'devito-{str(prefix)}-uid{os.getuid()}'
    tmpdir = Path(gettempdir()).joinpath(name)
    try:
        tmpdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = tmpdir.lstat()
    except FileExistsError:
        # Not a directory
        return _make_private_tempdir(name)

    is_dir = stat.S_ISDIR(st.st_mode)  # `lstat`, so not a symlink to one
    is_ours = st.st_uid == os.getuid()
    is_private = not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    if not (is_dir and is_ours and is_private):
        return _make_private_tempdir(name)

    return tmpdir


@cache
def _make_private_tempdir(name):
    tmpdir = Path(mkdtemp(prefix=f'{name}-'))
    warning(f"`{Path(gettempdir()).joinpath(name)}` is not a directory private "
            f"to the current user; using `{tmpdir}` instead, which will not be "
            "reused across runs. Remove the former to silence this warning")
    return tmpdir


def atomic_write(path, data, mode='w', *, overwrite=True):
    """
    Write `data` to `path` through a private temporary file in the same
    directory, then rename it into place. The rename is atomic, so a concurrent
    reader never sees a partial file: it reads either the previous content or
    the new one, and a reader that already opened the previous file keeps
    reading that one in full. The temporary file is removed if the write fails.

    With `overwrite=False`, publish through an exclusive hard link instead,
    preserving an existing destination. Missing parent directories are created.

    Note: the resulting file has the restrictive mode of the temporary file
    (0600, further restricted by the process umask).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpfile = mkstemp(dir=path.parent, prefix=f'{path.name}.', suffix='.tmp')
    try:
        try:
            f = os.fdopen(fd, mode)
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(tmpfile, path)
        else:
            with suppress(FileExistsError):
                os.link(tmpfile, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(tmpfile)
    return path
