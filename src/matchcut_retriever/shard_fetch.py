"""Fetch shards sequentially and retain clips matching action and language labels.

The downloader is an external command. This module only invokes it; it does not
implement downloading. Both CLI commands hold a dataset-wide advisory lock.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import logging
import math
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

LOGGER = logging.getLogger(__name__)
GIB = 1024**3
COLUMNS = ("video_id", "label", "lang", "size", "kept_path")
DESTINATIONS = {"live_action": "video_live", "mixed": "video_review", "uncertain": "video_review"}
EXIT_CODES = {"complete": 0, "floor": 3, "problems": 4}


@dataclass
class SplitResult:
    outcome: str = "complete"
    counts: Counter = field(default_factory=Counter)
    kept: int = 0
    bytes_kept: int = 0
    problems: int = 0

    def summarize(self) -> None:
        counts = ",".join(f"{label}/{reason}={count}"
                          for (label, reason), count in sorted(self.counts.items()))
        print(f"counts=[{counts}] kept={self.kept} bytes_kept={self.bytes_kept} "
              f"problems={self.problems} outcome={self.outcome}", flush=True)


def load_tables(labels_csv: Path, languages_csv: Path) -> tuple[dict, dict]:
    """Load the two lookups once, including CSVs with large unused fields."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10

    def read(path, required):
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("CSV is missing required columns")
            yield from reader

    labels = {row["video_id"]: row["label"]
              for row in read(labels_csv, {"video_id", "label"})}
    languages = {row["clip_id"]: (row["category"], row["lang"])
                 for row in read(languages_csv, {"clip_id", "category", "lang"})}
    return labels, languages


@contextmanager
def dataset_lock(root: Path):
    """Keep the lock file in place so all processes lock the same inode."""
    manifest_dir = root / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / ".shard_fetch.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _write_manifest(path: Path, rows: list[tuple]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=".shard_fetch-",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def split_tar(tar_path: Path, root: Path, labels: dict, language_rows: dict,
              languages: set[str], min_free_gib: float, delete_tar: bool = False) -> SplitResult:
    """Stream one TAR under the caller's dataset lock.

    Kept bytes include correctly sized clips reused from an earlier attempt.
    Existing complete manifests are never replaced, including legacy manifests.
    """
    result = SplitResult()
    rows = []
    floor = False
    try:
        with tarfile.open(tar_path, "r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".mp4"):
                    continue
                video_id = PurePosixPath(member.name).name[:-4]
                label = labels.get(video_id, "")
                category, lang = language_rows.get(video_id, ("missing", ""))
                kept_path = ""
                if not video_id or video_id not in labels:
                    reason = "skipped_missing_label"
                    result.problems += 1
                elif label not in DESTINATIONS:
                    reason = "skipped_label"
                elif category not in {"speech", "short"}:
                    reason = f"skipped_{category or 'missing'}"
                elif lang not in languages:
                    reason = "skipped_language"
                else:
                    destination = root / DESTINATIONS[label] / f"{video_id}.mp4"
                    partial = destination.with_name(destination.name + ".part")
                    try:
                        if destination.is_file() and destination.stat().st_size == member.size:
                            reason = "kept"
                        elif shutil.disk_usage(root).free - member.size < min_free_gib * GIB:
                            floor = True
                            reason = "skipped_floor"
                        else:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            with archive.extractfile(member) as source, partial.open("wb") as target:
                                shutil.copyfileobj(source, target)
                            if partial.stat().st_size != member.size:
                                raise OSError("Written size does not match TAR member")
                            os.replace(partial, destination)
                            reason = "kept"
                    except (OSError, tarfile.TarError):
                        result.problems += 1
                        reason = "skipped_write_problem"
                    finally:
                        partial.unlink(missing_ok=True)
                    if reason == "kept":
                        kept_path = destination.relative_to(root).as_posix()
                        result.kept += 1
                        result.bytes_kept += member.size
                rows.append((video_id, label, lang, member.size, kept_path))
                result.counts[label or "missing_label", reason] += 1
                if floor:
                    break
            if not floor:
                # tarfile can silently treat a damaged later header as EOF.
                # Recheck just the two end blocks at the last member's end;
                # additional zero padding to a GNU TAR record is valid.
                with tar_path.open("rb") as source:
                    source.seek(archive.offset)
                    end_blocks = bytes(2 * tarfile.BLOCKSIZE)
                    if source.read(len(end_blocks)) != end_blocks:
                        raise tarfile.ReadError("Missing or invalid TAR end-of-archive blocks")
    except (OSError, tarfile.TarError):
        result.problems += 1
        result.counts["tar", "read_problem"] += 1

    result.outcome = "problems" if result.problems else "floor" if floor else "complete"
    manifest_dir = root / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    complete = manifest_dir / f"{tar_path.name}.tsv"
    incomplete = manifest_dir / f"{tar_path.name}.incomplete.tsv"
    if result.outcome == "complete":
        if not complete.exists():
            _write_manifest(complete, rows)
        incomplete.unlink(missing_ok=True)
    else:
        _write_manifest(incomplete, rows)
    if delete_tar and result.outcome in {"complete", "floor"}:
        tar_path.unlink()
    result.summarize()
    return result


def estimate_tar_size(root: Path, fallback_gib: float = 45) -> int:
    """Estimate from complete manifests, accepting both old and new headers."""
    largest = None
    for path in (root / "manifest").glob("*.tsv"):
        if path.name.endswith(".incomplete.tsv"):
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            total = sum(int(row["size"]) for row in csv.DictReader(handle, delimiter="\t"))
        largest = total if largest is None else max(largest, total)
    return math.ceil(largest * 1.05) if largest is not None else math.ceil(fallback_gib * GIB)


def _log_step(root: Path, step: str, shard: int, result: SplitResult | None = None) -> None:
    LOGGER.info("%s shard=%d kept=%d bytes_kept=%d free_gib=%.3f", step, shard,
                result.kept if result else 0, result.bytes_kept if result else 0,
                shutil.disk_usage(root).free / GIB)


def run(args, labels: dict, language_rows: dict, languages: set[str]) -> int:
    for shard in range(args.start, args.end + 1):
        name = f"cinedance-video-part{shard:04d}.tar"
        if (args.root / "manifest" / f"{name}.tsv").exists():
            _log_step(args.root, "skip_complete", shard)
            continue
        estimate = estimate_tar_size(args.root, args.tar_gib_estimate)
        if shutil.disk_usage(args.root).free < args.min_free_gib * GIB + estimate:
            _log_step(args.root, "stop_estimate", shard)
            return 0
        command = shlex.split(args.downloader.replace("{shard}", str(shard)))
        (args.root / "video").mkdir(parents=True, exist_ok=True)
        for attempt in range(1, args.retries + 1):
            _log_step(args.root, f"download_attempt_{attempt}", shard)
            try:
                # Do not echo commands or external output into this module's logs.
                success = subprocess.run(command, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, check=False).returncode == 0
            except OSError:
                success = False
            if success:
                break
            if attempt < args.retries:
                _log_step(args.root, "retry", shard)
                time.sleep(args.retry_sleep)
        else:
            _log_step(args.root, "download_failed", shard)
            return 2
        tar_path = args.root / "video" / name
        if not tar_path.is_file():
            _log_step(args.root, "download_missing_tar", shard)
            return 2
        _log_step(args.root, "split", shard)
        result = split_tar(tar_path, args.root, labels, language_rows, languages,
                           args.min_free_gib, delete_tar=True)
        _log_step(args.root, result.outcome, shard, result)
        if result.outcome == "floor":
            return 0
        if result.outcome == "problems":
            return 4
    return 0


def _nonnegative(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("split", "run"):
        command = subcommands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--languages-csv", type=Path, required=True)
        command.add_argument("--languages", action="append", help="repeatable comma-separated codes (default: en)")
        command.add_argument("--min-free-gib", type=_nonnegative, default=50)
        if name == "split":
            command.add_argument("tar", type=Path)
            command.add_argument("--delete-tar", action="store_true")
        else:
            command.add_argument("--start", type=int, required=True)
            command.add_argument("--end", type=int, default=149)
            command.add_argument("--retries", type=int, default=5)
            command.add_argument("--retry-sleep", type=_nonnegative, default=120)
            command.add_argument("--tar-gib-estimate", type=_nonnegative, default=45)
            command.add_argument("--downloader", required=True)
    args = parser.parse_args(argv)
    if args.command == "run" and (args.start < 0 or args.end < args.start or args.retries < 1):
        parser.error("require 0 <= start <= end and retries >= 1")
    languages = {code.strip().lower() for item in (args.languages or ["en"])
                 for code in item.split(",") if code.strip()}
    if not languages:
        parser.error("--languages must contain at least one language code")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        with dataset_lock(args.root):
            labels, language_rows = load_tables(args.labels, args.languages_csv)
            if args.command == "run":
                return run(args, labels, language_rows, languages)
            result = split_tar(args.tar, args.root, labels, language_rows, languages,
                               args.min_free_gib, args.delete_tar)
            return EXIT_CODES[result.outcome]
    except BlockingIOError:
        LOGGER.error("Dataset lock is already held")
        return 4
    except (OSError, ValueError, csv.Error, KeyError):
        LOGGER.error("Shard operation failed; check input files and available disk space")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
