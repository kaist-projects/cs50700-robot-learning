"""Read an uncompressed HDF5 ZIP member without extraction or slow ZIP seeks."""
from __future__ import annotations
from contextlib import contextmanager
import io
from pathlib import Path
import struct
import zipfile

class StoredZipMember(io.RawIOBase):
    """Read-only seekable bounded view into a ZIP_STORED member.

    This validates bounds/header metadata, but does not scan the entire member to
    check its ZIP CRC. HDF5 readers may seek to any position without reading the
    preceding bytes again, unlike ZipExtFile.
    """
    def __init__(self, archive: str | Path, member: str):
        super().__init__()
        with zipfile.ZipFile(archive, 'r') as z:
            info = z.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError('Direct access requires a ZIP_STORED member')
        if info.flag_bits & 1:
            raise ValueError('Encrypted ZIP members are not supported')
        if info.compress_size != info.file_size:
            raise ValueError('Invalid ZIP_STORED compressed/uncompressed sizes')
        self._stream = open(archive, 'rb')
        try:
            self._stream.seek(info.header_offset)
            header = self._stream.read(30)
            if len(header) != 30 or header[:4] != b'PK\x03\x04':
                raise ValueError('Invalid ZIP local-file header')
            if struct.unpack_from('<H', header, 8)[0] != zipfile.ZIP_STORED:
                raise ValueError('Local ZIP compression type disagrees with directory')
            name_size, extra_size = struct.unpack_from('<HH', header, 26)
            self._start = info.header_offset + 30 + name_size + extra_size
            self._size = info.file_size
            if self._start + self._size > Path(archive).stat().st_size:
                raise ValueError('ZIP member exceeds archive bounds')
            self._pos = 0
        except BaseException:
            self._stream.close()
            raise
    def readable(self):
        return True
    def seekable(self):
        return True
    def writable(self):
        return False
    def tell(self):
        self._checkClosed()
        return self._pos
    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError('Invalid whence')
        if target < 0:
            raise ValueError('Negative seek position')
        self._pos = target
        return target
    def readinto(self, buffer):
        self._checkClosed()
        count = max(0, min(len(buffer), self._size - self._pos))
        self._stream.seek(self._start + self._pos)
        size = self._stream.readinto(memoryview(buffer)[:count])
        self._pos += size
        return size
    def close(self):
        if not self.closed and hasattr(self, '_stream'):
            self._stream.close()
        super().close()

@contextmanager
def open_hdf5(archive, member='camera_shutter_dataset/camera_shutter_random.hdf5'):
    import h5py
    with StoredZipMember(archive, member) as stream:
        with h5py.File(stream, 'r') as h5:
            yield h5
