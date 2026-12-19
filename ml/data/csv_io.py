"""Version-1 streaming CSV parsing with formatting-stable identity.

Only UTF-8 comma CSV is supported. Values stay strings: empty cells represent
missing input; NA, numeric spellings and whitespace are preserved. Canonical
identity includes ordered headers/records, ignores BOM, quoting and line-ending
style, and normalizes embedded CR/CRLF to LF. No statistical inference occurs.
Paths are internal service inputs, never names supplied directly by HTTP clients.
"""

import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ml.contracts import ResourceLimits
from ml.data.validation import CsvValidationError

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass(frozen=True, slots=True)
class ValidatedDataset:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...] = field(repr=False)
    byte_count: int
    raw_sha256: str
    canonical_sha256: str
    parse_policy_version: int = 1

    @property
    def row_count(self) -> int:
        return len(self.rows)


def _signature(info: os.stat_result) -> tuple[int, int, int, int]:
    # Python 3.12 Windows stat/fstat disagree on ctime after file rewrites.
    # Device, file identity, size and modification time share the same semantics.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class _BoundedSource(io.RawIOBase):
    """Hash exactly the bytes decoded, with at most one byte beyond the cap."""

    def __init__(self, source, limit: int) -> None:
        self.source = source
        self.limit = limit
        self.byte_count = 0
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        chunk = self.source.read(min(len(buffer), self.limit - self.byte_count + 1))
        self.byte_count += len(chunk)
        if self.byte_count > self.limit:
            raise CsvValidationError("upload_too_large", "CSV exceeds the byte limit.")
        self.digest.update(chunk)
        buffer[:len(chunk)] = chunk
        return len(chunk)


def _checked_lines(text: io.TextIOWrapper, limits: ResourceLimits) -> Iterator[str]:
    # csv.reader(strict=True) alone accepts quotes embedded in unquoted fields.
    max_cell = limits.max_cell_bytes
    max_record = limits.preprocessing_bytes // 3
    max_cols = limits.max_columns
    state = "start"
    columns, cell_bytes, record_bytes = 1, 0, 0
    parts: list[str] = []
    for chunk in iter(lambda: text.read(65536), ""):
        if _CONTROL_RE.search(chunk) is not None:
            raise CsvValidationError("binary_input", "CSV contains unsupported control characters.")
        if state in ("start", "unquoted") and '"' not in chunk:
            lines = chunk.split("\n")
            if len(lines) > 1:
                if parts:
                    first = "".join(parts) + lines[0]
                    parts.clear()
                else:
                    first = lines[0]
                lines[0] = first
                # Validate and yield all complete unquoted lines via C fast-path.
                for line in lines[:-1]:
                    line_bytes = len(line) + 1 if line.isascii() else len(line.encode("utf-8")) + 1
                    if line_bytes > max_record:
                        raise CsvValidationError("parsed_memory_limit", "Parsed CSV exceeds the memory budget.")
                    if line.count(",") + 1 > max_cols:
                        raise CsvValidationError("too_many_columns", "CSV exceeds the column limit.")
                    if line_bytes - 1 > max_cell:
                        for cell in line.split(","):
                            c_len = len(cell) if cell.isascii() else len(cell.encode("utf-8"))
                            if c_len > max_cell:
                                raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                    yield line + "\n"
                tail = lines[-1]
                columns, cell_bytes, record_bytes = 1, 0, 0
                state = "start"
                if tail:
                    tail_bytes = len(tail) if tail.isascii() else len(tail.encode("utf-8"))
                    if tail_bytes > max_record:
                        raise CsvValidationError("parsed_memory_limit", "Parsed CSV exceeds the memory budget.")
                    columns = tail.count(",") + 1
                    if columns > max_cols:
                        raise CsvValidationError("too_many_columns", "CSV exceeds the column limit.")
                    if tail_bytes > max_cell:
                        for cell in tail.split(","):
                            c_len = len(cell) if cell.isascii() else len(cell.encode("utf-8"))
                            if c_len > max_cell:
                                raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                    last_comma = tail.rfind(",")
                    last_part = tail[last_comma + 1:] if last_comma >= 0 else tail
                    cell_bytes = len(last_part) if last_part.isascii() else len(last_part.encode("utf-8"))
                    record_bytes = tail_bytes
                    state = "start" if last_part == "" else "unquoted"
                    parts.append(tail)
                continue
            # Single partial unquoted chunk with no newline yet: check bounds and carry.
            c_bytes = len(chunk) if chunk.isascii() else len(chunk.encode("utf-8"))
            record_bytes += c_bytes
            if record_bytes > max_record:
                raise CsvValidationError("parsed_memory_limit", "Parsed CSV exceeds the memory budget.")
            commas = chunk.count(",")
            if commas:
                columns += commas
                if columns > max_cols:
                    raise CsvValidationError("too_many_columns", "CSV exceeds the column limit.")
                segs = chunk.split(",")
                first_seg = segs[0]
                if cell_bytes + (len(first_seg) if first_seg.isascii() else len(first_seg.encode("utf-8"))) > max_cell:
                    raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                for mid in segs[1:-1]:
                    if (len(mid) if mid.isascii() else len(mid.encode("utf-8"))) > max_cell:
                        raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                last_seg = segs[-1]
                cell_bytes = len(last_seg) if last_seg.isascii() else len(last_seg.encode("utf-8"))
                if cell_bytes > max_cell:
                    raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                state = "start" if last_seg == "" else "unquoted"
            else:
                cell_bytes += c_bytes
                if cell_bytes > max_cell:
                    raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                state = "unquoted"
            parts.append(chunk)
            continue

        start = 0
        for index, char in enumerate(chunk):
            char_bytes = 1 if ord(char) < 128 else len(char.encode("utf-8"))
            if state == "quoted":
                if char == '"':
                    state = "closed"
                else:
                    cell_bytes += char_bytes
            elif state == "closed":
                if char == '"':
                    state = "quoted"
                    cell_bytes += 1
                elif char in ",\n":
                    state = "start"
                else:
                    raise CsvValidationError("invalid_csv", "CSV quoting is invalid.")
            elif char == '"':
                if state != "start":
                    raise CsvValidationError("invalid_csv", "CSV quoting is invalid.")
                state = "quoted"
            elif char in ",\n":
                state = "start"
            else:
                state = "unquoted"
                cell_bytes += char_bytes
            record_bytes += char_bytes
            if cell_bytes > max_cell:
                raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
            if record_bytes > max_record:
                raise CsvValidationError("parsed_memory_limit", "Parsed CSV exceeds the memory budget.")
            if state == "start":
                cell_bytes = 0
                if char == ",":
                    columns += 1
                    if columns > max_cols:
                        raise CsvValidationError("too_many_columns", "CSV exceeds the column limit.")
                elif char == "\n":
                    columns, record_bytes = 1, 0
            if char == "\n":
                parts.append(chunk[start:index + 1])
                yield "".join(parts)
                parts.clear()
                start = index + 1
        if start < len(chunk):
            parts.append(chunk[start:])
    if parts:
        yield "".join(parts)


def validate_csv(
    path: Path, limits: ResourceLimits, *, expected_root: Path | None = None,
) -> ValidatedDataset:
    """Parse and hash a private file in one bounded pass; reject substitution.

    A single stream avoids rereading a mutable source for hashing versus parsing.
    Device/inode/size/timestamp checks detect ordinary concurrent replacement;
    this is not a defense against a malicious owner of the local machine.
    """
    try:
        if ".." in path.parts or path.is_symlink():
            raise CsvValidationError("unsafe_path", "CSV path is not permitted.")
        resolved = path.resolve(strict=True)
        if resolved != path.absolute():
            raise CsvValidationError("unsafe_path", "CSV path cannot use redirected components.")
        if expected_root is not None and not resolved.is_relative_to(expected_root.resolve(strict=True)):
            raise CsvValidationError("unsafe_path", "CSV path is outside private storage.")
        initial = resolved.stat()
        if not stat.S_ISREG(initial.st_mode):
            raise CsvValidationError("unsafe_path", "CSV source must be a regular file.")
        if initial.st_size > limits.upload_bytes:
            raise CsvValidationError("upload_too_large", "CSV exceeds the byte limit.")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(resolved, flags), "rb") as source:
            if _signature(os.fstat(source.fileno())) != _signature(initial):
                raise CsvValidationError("source_changed", "CSV source changed during validation.")
            bounded = _BoundedSource(source, limits.upload_bytes)
            with io.TextIOWrapper(io.BufferedReader(bounded), encoding="utf-8-sig", newline=None) as text:
                reader = csv.reader(_checked_lines(text, limits), strict=True)
                columns = tuple(next(reader, ()))
                if not columns or any(not name.strip() for name in columns):
                    raise CsvValidationError("invalid_header", "CSV requires nonempty column names.")
                if len(set(columns)) != len(columns):
                    raise CsvValidationError("duplicate_header", "CSV column names must be unique.")
                if len(columns) > limits.max_columns:
                    raise CsvValidationError("too_many_columns", "CSV exceeds the column limit.")
                canonical = hashlib.sha256(b"modelarena-csv-v1\n")
                rows: list[tuple[str, ...]] = []
                memory_bytes = 0
                max_cell_bytes = limits.max_cell_bytes
                safe_cell_chars = max_cell_bytes // 4
                max_mem = limits.preprocessing_bytes
                dumps = json.dumps
                getsizeof = sys.getsizeof
                canonical_update = canonical.update

                def record(values: tuple[str, ...]) -> None:
                    nonlocal memory_bytes
                    for cell in values:
                        if len(cell) > safe_cell_chars and len(cell.encode("utf-8")) > max_cell_bytes:
                            raise CsvValidationError("cell_too_large", "CSV exceeds the cell byte limit.")
                    # Conservative allowance for tuple/list growth and canonical encoding.
                    memory_bytes += 3 * (getsizeof(values) + 16
                                         + sum(getsizeof(cell) for cell in values))
                    if memory_bytes > max_mem:
                        raise CsvValidationError("parsed_memory_limit", "Parsed CSV exceeds the memory budget.")
                    canonical_update(dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                    canonical_update(b"\n")

                record(columns)
                for row in reader:
                    if len(rows) >= limits.max_rows:
                        raise CsvValidationError("too_many_rows", "CSV exceeds the row limit.")
                    if len(row) != len(columns):
                        raise CsvValidationError("irregular_rows", "CSV rows must match the header width.")
                    values = tuple(row)
                    record(values)
                    rows.append(values)
                if not rows:
                    raise CsvValidationError("empty_data", "CSV requires at least one data row.")
                if (_signature(os.fstat(source.fileno())) != _signature(initial)
                        or _signature(resolved.stat()) != _signature(initial)):
                    raise CsvValidationError("source_changed", "CSV source changed during validation.")
                return ValidatedDataset(columns, tuple(rows), bounded.byte_count,
                                        bounded.digest.hexdigest(), canonical.hexdigest())
    except CsvValidationError:
        raise
    except (OSError, RuntimeError):
        raise CsvValidationError("unreadable_source", "CSV source is unavailable or unsafe.") from None
    except (UnicodeError, csv.Error):
        raise CsvValidationError("invalid_csv", "CSV must be valid UTF-8 with well-formed records.") from None
