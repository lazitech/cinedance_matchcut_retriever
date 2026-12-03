import csv
import fcntl
import io
import shlex
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from matchcut_retriever import shard_fetch


def make_tar(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    labels = write_csv(tmp_path / "labels.csv", ["video_id", "label"], [
        {"video_id": name, "label": label} for name, label in [
            ("live", "live_action"), ("ko", "live_action"),
            ("silent", "live_action"), ("animation", "animation"),
            ("mixed", "mixed"), ("uncertain", "uncertain"),
            ("no_lang", "live_action"),
        ]
    ])
    languages = write_csv(tmp_path / "languages.csv", ["clip_id", "category", "lang"], [
        {"clip_id": name, "category": category, "lang": lang}
        for name, category, lang in [
            ("live", "speech", "en"), ("ko", "short", "ko"),
            ("silent", "no_speech", ""), ("animation", "speech", "en"),
            ("mixed", "short", "en"), ("uncertain", "speech", "en"),
            ("no_label", "speech", "en"),
        ]
    ])
    return root, labels, languages


def split_args(root, labels, languages, tar, *extra):
    return ["split", str(tar), "--root", str(root), "--labels", str(labels),
            "--languages-csv", str(languages), "--min-free-gib", "0", *extra]


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames
        rows = list(reader)
    return fields, rows


def test_matrix_problem_and_incomplete_manifest(dataset, capsys):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    names = ["live", "ko", "silent", "animation", "mixed", "uncertain", "no_lang", "no_label"]
    make_tar(tar, [(f"nested/{name}.mp4", name.encode()) for name in names] + [("readme.txt", b"x")])
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 4
    manifest = root / "manifest" / (tar.name + ".incomplete.tsv")
    fields, rows = read_manifest(manifest)
    assert fields == ["video_id", "label", "lang", "size", "kept_path"]
    assert [row["video_id"] for row in rows] == names
    assert {row["video_id"] for row in rows if row["kept_path"]} == {"live", "mixed", "uncertain"}
    assert (root / "video_live/live.mp4").read_bytes() == b"live"
    assert (root / "video_review/mixed.mp4").read_bytes() == b"mixed"
    assert (root / "video_review/uncertain.mp4").read_bytes() == b"uncertain"
    assert not (root / "manifest" / (tar.name + ".tsv")).exists()
    assert tar.exists()
    assert "problem" in capsys.readouterr().out.lower()


def test_complete_manifest_idempotent_and_language_list(dataset, monkeypatch):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live"), ("deep/ko.mp4", b"ko")])
    args = split_args(root, labels, languages, tar, "--languages", "en,fr", "--languages", "ko")
    assert shard_fetch.main(args) == 0
    fields, rows = read_manifest(root / "manifest" / (tar.name + ".tsv"))
    assert fields == ["video_id", "label", "lang", "size", "kept_path"]
    assert [row["lang"] for row in rows] == ["en", "ko"]
    assert (root / "video_live/ko.mp4").read_bytes() == b"ko"
    # A same-sized existing destination must not be opened or replaced.
    monkeypatch.setattr(shard_fetch.shutil, "copyfileobj", lambda *a, **k: pytest.fail("rewrote clip"))
    assert shard_fetch.main(args) == 0


def test_size_mismatch_is_problem(dataset, monkeypatch):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live")])
    monkeypatch.setattr(shard_fetch.shutil, "copyfileobj", lambda source, dest, *a, **kw: dest.write(b"x"))
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 4
    assert tar.exists()
    assert not (root / "video_live/live.mp4").exists()
    assert not (root / "video_live/live.mp4.part").exists()
    assert (root / "manifest" / (tar.name + ".incomplete.tsv")).exists()


@pytest.mark.parametrize("damage", ["short_header", "bad_checksum", "short_data",
                                    "missing_end", "short_end", "nonzero_end"])
def test_corrupt_archive_is_incomplete_and_preserved(dataset, damage):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    # Each four-byte member occupies one 512-byte header and one data block.
    make_tar(tar, [("live.mp4", b"live"), ("mixed.mp4", b"mix!")])
    data = bytearray(tar.read_bytes())
    if damage == "short_header":
        data = data[:1024 + 100]
    elif damage == "bad_checksum":
        data[1024 + 148] ^= 1
    elif damage == "short_data":
        data = data[:1536 + 2]
    elif damage == "missing_end":
        data = data[:2048]
    elif damage == "short_end":
        data = data[:2048 + 512]
    else:
        data[2048 + 512] = 1
    tar.write_bytes(data)

    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 4
    assert tar.exists()
    assert (root / "video_live/live.mp4").read_bytes() == b"live"
    assert (root / "manifest" / (tar.name + ".incomplete.tsv")).exists()
    assert not (root / "manifest" / (tar.name + ".tsv")).exists()
    assert not list(root.rglob("*.part"))


@pytest.mark.parametrize("record_padding", [True, False])
def test_valid_archive_end_is_complete(dataset, record_padding):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live"), ("mixed.mp4", b"mix!")])
    assert tar.stat().st_size == 10240
    if not record_padding:
        # Two zero blocks suffice even without a full 10240-byte record.
        tar.write_bytes(tar.read_bytes()[:2048 + 1024])
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 0
    assert not tar.exists()
    assert (root / "manifest" / (tar.name + ".tsv")).exists()
    assert not (root / "manifest" / (tar.name + ".incomplete.tsv")).exists()


def test_floor_removes_tar_and_partial_file(dataset, monkeypatch):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live"), ("mixed.mp4", b"mixed!"), ("uncertain.mp4", b"x")])
    (root / "video_review").mkdir()
    (root / "video_review/mixed.mp4.part").write_bytes(b"stale")
    monkeypatch.setattr(shard_fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=shard_fetch.GIB + 5))
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--min-free-gib", "1", "--delete-tar")) == 3
    assert not tar.exists()
    assert (root / "video_live/live.mp4").read_bytes() == b"live"
    assert not (root / "video_review/mixed.mp4.part").exists()
    assert not (root / "video_review/uncertain.mp4").exists()
    _, rows = read_manifest(root / "manifest" / (tar.name + ".incomplete.tsv"))
    assert [row["video_id"] for row in rows] == ["live", "mixed"]
    assert not (root / "manifest" / (tar.name + ".tsv")).exists()


def test_problem_before_floor_retains_tar(dataset, monkeypatch):
    root, labels, languages = dataset
    tar = root / "video" / "cinedance-video-part0016.tar"
    make_tar(tar, [("no_label.mp4", b"x"), ("live.mp4", b"live")])
    monkeypatch.setattr(shard_fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=3))
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 4
    assert tar.exists()


def downloader(tmp_path, root, failures=0, produce=True):
    script = tmp_path / "downloader.py"
    counter = tmp_path / "attempts"
    script.write_text(
        "import io, pathlib, sys, tarfile\n"
        f"counter = pathlib.Path({str(counter)!r})\n"
        "attempt = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(attempt))\n"
        f"if attempt <= {failures}: sys.exit(1)\n"
        f"if {produce!r}:\n"
        f"    root = pathlib.Path({str(root)!r})\n"
        "    path = root / 'video' / f'cinedance-video-part{int(sys.argv[1]):04d}.tar'\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    with tarfile.open(path, 'w') as archive:\n"
        "        info = tarfile.TarInfo('nested/live.mp4')\n"
        "        info.size = 4\n"
        "        archive.addfile(info, io.BytesIO(b'live'))\n",
        encoding="utf-8",
    )
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))} {{shard}}", counter


def run_args(root, labels, languages, command, *extra):
    return ["run", "--root", str(root), "--labels", str(labels), "--languages-csv", str(languages),
            "--start", "16", "--end", "16", "--min-free-gib", "0", "--tar-gib-estimate", "0",
            "--retry-sleep", "0", "--downloader", command, *extra]


def test_run_skips_completed_then_retries_and_succeeds(dataset, tmp_path):
    root, labels, languages = dataset
    manifest_dir = root / "manifest"
    manifest_dir.mkdir()
    existing = manifest_dir / "cinedance-video-part0016.tar.tsv"
    original = "video_id\tlabel\tsize\tkept_path\nold\tlive_action\t1\told.mp4\n"
    existing.write_text(original)
    command, counter = downloader(tmp_path, root, failures=1)
    args = run_args(root, labels, languages, command, "--end", "17", "--retries", "2")
    assert shard_fetch.main(args) == 0
    assert counter.read_text() == "2"
    assert existing.read_text() == original
    assert (manifest_dir / "cinedance-video-part0017.tar.tsv").exists()
    assert (root / "video_live/live.mp4").read_bytes() == b"live"
    assert not (root / "video/cinedance-video-part0017.tar").exists()


def test_run_estimate_stops_before_downloader(dataset, tmp_path, monkeypatch):
    root, labels, languages = dataset
    manifest_dir = root / "manifest"
    manifest_dir.mkdir()
    (manifest_dir / "old.tar.tsv").write_text("video_id\tlabel\tsize\tkept_path\na\tlive_action\t100\t\n")
    (manifest_dir / "old.tar.incomplete.tsv").write_text("video_id\tlabel\tsize\tkept_path\na\tlive_action\t999999\t\n")
    command, counter = downloader(tmp_path, root)
    monkeypatch.setattr(shard_fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=104))
    assert shard_fetch.main(run_args(root, labels, languages, command)) == 0
    assert not counter.exists()


@pytest.mark.parametrize("failures,produce", [(3, True), (0, False)])
def test_run_downloader_failure(dataset, tmp_path, failures, produce):
    root, labels, languages = dataset
    command, counter = downloader(tmp_path, root, failures, produce)
    assert shard_fetch.main(run_args(root, labels, languages, command, "--retries", "2")) == 2
    assert int(counter.read_text()) == (2 if failures else 1)


def test_run_floor_is_normal_stop(dataset, tmp_path, monkeypatch):
    root, labels, languages = dataset
    command, counter = downloader(tmp_path, root)
    monkeypatch.setattr(shard_fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=3))
    assert shard_fetch.main(run_args(root, labels, languages, command)) == 0
    assert counter.read_text() == "1"
    assert not (root / "video/cinedance-video-part0016.tar").exists()
    assert (root / "manifest/cinedance-video-part0016.tar.incomplete.tsv").exists()


def test_run_problem_keeps_tar(dataset, tmp_path):
    root, labels, languages = dataset
    write_csv(labels, ["video_id", "label"], [])
    command, counter = downloader(tmp_path, root)
    assert shard_fetch.main(run_args(root, labels, languages, command)) == 4
    assert counter.read_text() == "1"
    assert (root / "video/cinedance-video-part0016.tar").exists()
    assert (root / "manifest/cinedance-video-part0016.tar.incomplete.tsv").exists()


def test_estimate_uses_largest_complete_sum_and_fallback(tmp_path):
    root = tmp_path / "root"
    manifest = root / "manifest"
    manifest.mkdir(parents=True)
    assert shard_fetch.estimate_tar_size(root, 2) == 2 * shard_fetch.GIB
    (manifest / "legacy.tar.tsv").write_text(
        "video_id\tlabel\tsize\tkept_path\na\tlive_action\t30\t\nb\tmixed\t70\t\n")
    (manifest / "new.tar.tsv").write_text(
        "video_id\tlabel\tlang\tsize\tkept_path\na\tlive_action\ten\t110\t\n")
    (manifest / "partial.tar.incomplete.tsv").write_text(
        "video_id\tlabel\tsize\tkept_path\na\tlive_action\t999999\t\n")
    assert shard_fetch.estimate_tar_size(root, 2) == 116


def test_legacy_manifest_preserved_and_large_csv_field(dataset):
    root, labels, languages = dataset
    write_csv(labels, ["video_id", "label", "notes"], [
        {"video_id": "live", "label": "live_action", "notes": "x" * 150000},
    ])
    tar = root / "video/cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live")])
    manifest = root / "manifest"
    manifest.mkdir()
    old = manifest / (tar.name + ".tsv")
    original = b"video_id\tlabel\tsize\tkept_path\nlive\tlive_action\t4\tvideo_live/live.mp4\n"
    old.write_bytes(original)
    assert shard_fetch.main(split_args(root, labels, languages, tar, "--delete-tar")) == 0
    assert old.read_bytes() == original
    assert not tar.exists()


def test_nonregular_mp4_members_are_ignored(dataset):
    root, labels, languages = dataset
    tar = root / "video/cinedance-video-part0016.tar"
    tar.parent.mkdir()
    with tarfile.open(tar, "w") as archive:
        directory = tarfile.TarInfo("directory.mp4")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        link = tarfile.TarInfo("link.mp4")
        link.type = tarfile.SYMTYPE
        link.linkname = "elsewhere"
        archive.addfile(link)
    assert shard_fetch.main(split_args(root, labels, languages, tar)) == 0
    _, rows = read_manifest(root / "manifest" / (tar.name + ".tsv"))
    assert rows == []


def test_lock_contention_for_both_commands(dataset, tmp_path):
    root, labels, languages = dataset
    manifest = root / "manifest"
    manifest.mkdir()
    tar = root / "video/cinedance-video-part0016.tar"
    make_tar(tar, [("live.mp4", b"live")])
    command, counter = downloader(tmp_path, root)
    with (manifest / ".shard_fetch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert shard_fetch.main(split_args(root, labels, languages, tar)) != 0
        assert shard_fetch.main(run_args(root, labels, languages, command)) != 0
    assert not counter.exists()
    assert not (root / "video_live/live.mp4").exists()
