"""Verified reader for the nine pinned ds003626 files. Not a general FIFF reader."""

import hashlib
import json
import pickletools
import shutil
import struct
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import FS

MANIFEST = json.loads(Path(__file__).with_name("sources.json").read_text())


def check(path, spec):
    if path.stat().st_size != spec["size"]:
        raise ValueError(f"Unexpected file size: {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")


def acquire(root, download=False):
    """Reuse verified files. Network access is explicit. Never overwrite existing data."""
    root = Path(root).expanduser()
    for name, spec in MANIFEST.items():
        path = root / name
        if path.exists():
            check(path, spec)
            continue
        if not download:
            raise FileNotFoundError(f"Missing {path}. See README for the source download.")
        root.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {name} ({spec['size'] / 1e6:.1f} MB)", flush=True)
        with NamedTemporaryFile(dir=root, delete=False, suffix=".part") as tmp:
            part = Path(tmp.name)
        try:
            with urllib.request.urlopen(spec["url"], timeout=180) as remote, part.open("wb") as out:
                shutil.copyfileobj(remote, out, length=1048576)
            check(part, spec)
            path.hardlink_to(part)
        finally:
            part.unlink(missing_ok=True)
    return root


def read_events(file, session):
    # The authors stored int64 arrays in protocol-2 files. Read literal data only.
    # Do not execute pickle instructions or import anything named in the file.
    literals = [v for op, v, _ in pickletools.genops(file.read_bytes())
                if op.name == "BINUNICODE"]
    if "i8" not in literals or "<" not in literals:
        raise ValueError("Unexpected event encoding")
    raw = max(literals, key=len).encode("latin1")
    events = np.frombuffer(raw, dtype="<i8").reshape(-1, 4)
    n = 100 if session == 3 else 200
    if (len(events) != n or not np.all(events[:, 3] == session)
            or not np.isin(events[:, 1], np.arange(4)).all()
            or not np.all(np.diff(events[:, 0]) > 0)):
        raise ValueError("Event matrix failed the participant 01 checks")
    # Four long pauses mark the five runs. Timestamps here are at the raw 1024 Hz.
    runs = np.r_[0, np.cumsum(np.diff(events[:, 0]) > 30 * 1024)]
    if (not np.array_equal(runs, np.repeat(np.arange(5), n // 5))
            or not np.array_equal(events[:, 2], np.array([0, 1, 1, 2, 2])[runs])):
        raise ValueError("Unexpected run order")
    return events, runs + 5 * (session - 1)


def read_fif(path, events, channels):
    """Memory map the dense, double-precision, unit-calibrated epoch matrix."""
    metadata, names = {}, []
    matrix = None
    total = path.stat().st_size
    with path.open("rb") as f:
        while header := f.read(16):
            tag, kind, size, jump = struct.unpack(">iIii", header)
            pos = f.tell()
            if size < 0 or pos + size > total or jump not in (-1, 0):
                raise ValueError("Unsupported FIFF layout")
            if tag in (200, 201, 208, 209):  # nchan, sampling rate, first, last
                metadata[tag] = struct.unpack(">f" if tag == 201 else ">i", f.read(size))[0]
            elif tag == 203:  # channel descriptor
                record = f.read(size)
                if struct.unpack(">ff", record[12:20]) != (1., 1.):
                    raise ValueError("Expected unit channel calibration")
                names.append(record[-16:].rstrip(b"\0").decode("ascii"))
            elif tag == 3561:  # sample, previous code, cue trigger
                metadata[tag] = np.frombuffer(f.read(size), dtype=">i4").reshape(-1, 3)
            elif tag == 302:  # FIFF_EPOCH
                f.seek(pos + size - 16)
                nt, nc, n, ndim = struct.unpack(">4i", f.read(16))
                if (kind != 0x40000005 or ndim != 3 or size != n * nc * nt * 8 + 16
                        or (n, nc, nt) != (len(events), channels, 1153) or matrix is not None):
                    raise ValueError("Unexpected epoch dimensions or encoding")
                matrix = np.memmap(path, mode="r", dtype=">f8", offset=pos, shape=(n, nc, nt))
            f.seek(pos + size)
            if jump == -1:
                break
    if (matrix is None or len(set(names)) != channels or len(names) != channels
            or [metadata[k] for k in (200, 201, 208, 209)] != [channels, FS, -128, 1024]):
        raise ValueError("Channel or timing mismatch")
    if (not np.array_equal(metadata[3561][:, 0], events[:, 0])
            or not np.array_equal(metadata[3561][:, 2], events[:, 1] + 31)):
        raise ValueError("FIF triggers and word labels disagree")
    return matrix, names
