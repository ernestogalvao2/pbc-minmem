"""Zero-dependency PEP 517 build backend for pbc-minmem.

Compiles `libpbc_minmem.{dylib,so}` via `make libpbc` and packages `pbc_minmem.py`
plus the shared library into a platform wheel using only the Python standard library
(works offline and under `pip install --no-build-isolation .` on Python 3.10-3.13+).
"""
from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_NAME = "pbc_minmem"
VERSION = "1.0.0"
LIB_NAME = "libpbc_minmem.dylib" if sys.platform == "darwin" else "libpbc_minmem.so"


def _platform_tag() -> str:
    plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    return plat


def _wheel_tag() -> str:
    return f"py3-none-{_platform_tag()}"


def _metadata_text() -> str:
    return (
        "Metadata-Version: 2.1\n"
        f"Name: pbc-minmem\n"
        f"Version: {VERSION}\n"
        "Summary: Adaptive Pauli-based computation, hybrid estimation, and controller-latency profiling\n"
        "Author: Ernesto F. Galvão\n"
        "License: MIT\n"
        "Requires-Python: >=3.10\n"
    )


def _wheel_file_text() -> str:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: pbc-minmem-pep517\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {_wheel_tag()}\n"
    )


def _record_entry(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}\n"


def get_requires_for_build_wheel(config_settings: dict | None = None) -> list[str]:
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: dict | None = None
) -> str:
    dist_info = f"{DIST_NAME}-{VERSION}.dist-info"
    out = Path(metadata_directory) / dist_info
    out.mkdir(parents=True, exist_ok=True)
    (out / "METADATA").write_text(_metadata_text(), encoding="utf-8")
    (out / "WHEEL").write_text(_wheel_file_text(), encoding="utf-8")
    for notice_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        src = ROOT / notice_name
        if src.exists():
            (out / notice_name).write_bytes(src.read_bytes())
    return dist_info


def build_wheel(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    jobs = str(max(1, os.cpu_count() or 1))
    subprocess.run(["make", f"-j{jobs}", "libpbc"], cwd=str(ROOT), check=True)
    lib_path = ROOT / "build" / LIB_NAME
    py_path = ROOT / "python" / "pbc_minmem.py"
    if not lib_path.exists():
        raise FileNotFoundError(f"Expected shared library was not built: {lib_path}")

    wheel_name = f"{DIST_NAME}-{VERSION}-{_wheel_tag()}.whl"
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = f"{DIST_NAME}-{VERSION}.dist-info"

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _add(arcname: str, data: bytes, mode: int = 0o644) -> None:
            zi = zipfile.ZipInfo(arcname)
            zi.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(zi, data)
            records.append(_record_entry(arcname, data))

        _add("pbc_minmem.py", py_path.read_bytes(), 0o644)
        _add(LIB_NAME, lib_path.read_bytes(), 0o755)
        _add(f"{dist_info}/METADATA", _metadata_text().encode("utf-8"))
        _add(f"{dist_info}/WHEEL", _wheel_file_text().encode("utf-8"))
        for notice_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            src = ROOT / notice_name
            if not src.exists():
                raise FileNotFoundError(f"Required license/notice file missing: {src}")
            _add(f"{dist_info}/{notice_name}", src.read_bytes())
        rec_name = f"{dist_info}/RECORD"
        records.append(f"{rec_name},,\n")
        zf.writestr(rec_name, "".join(records).encode("utf-8"))

    return wheel_name
