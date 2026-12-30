"""Task 8b: the shared file helpers (paths). M2's Task 1 adds the folder maker, the rename text and the byte helpers."""
import argparse
import hashlib
import io
import json
import os
import zipfile

import numpy as np
import pytest

import compare as K
import draw_usd as D
import encode as E
import frame_ref as F
import paths
import paths as P
import render_frames as RF
import scene_usd as U

# the helpers that live in paths only (M2 Task 1 moved the rename wordings, encode's _npy_bytes and the json writers)
PRIVATE_COPIES = ("_read_json", "_read_bytes", "_write_new", "_shown", "_dataset_name", "_scene_name", "RENAME",
                  "rename_text", "json_bytes", "_npy_bytes", "make_folder")


def test_write_new_never_overwrites(tmp_path):
    path = str(tmp_path / "a.bin")
    P.write_new(path, b"a")
    with pytest.raises(FileExistsError):
        P.write_new(path, b"b")
    assert (tmp_path / "a.bin").read_bytes() == b"a"

def test_read_json_names_the_file(tmp_path):
    bad, good = tmp_path / "bad.json", tmp_path / "good.json"
    bad.write_text("{", encoding="utf-8")
    good.write_text('{"k": 1}', encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        P.read_json(str(bad))
    assert str(refusal.value).startswith(str(bad))
    assert P.read_json(str(good)) == {"k": 1}

def test_readers_use_the_guard(tmp_path):
    path = tmp_path / "closed_labels" / "x.json"          # the guard refuses the mark in any path, tmp_path included
    path.parent.mkdir()
    path.write_text("{}", encoding="utf-8")
    for read in (P.read_bytes, P.read_json):
        with pytest.raises(PermissionError):            # the file holds valid JSON: without the guard, it is read
            read(str(path))

def test_shown(tmp_path):
    assert P.shown(os.path.join(P.PROJECT, "work", "out", "isaac", "LOG.md")) == "work/out/isaac/LOG.md"
    path = tmp_path / "a.txt"
    path.write_bytes(b"")
    assert P.shown(str(path)) == str(path)

def test_folder_name():
    assert P.folder_name("gercekci-v2", "dataset") == "gercekci-v2"
    for text in ("", ".", "..", "a/b", "a\\b", "C:/x"):
        for what in ("dataset", "scene"):
            with pytest.raises(argparse.ArgumentTypeError) as refusal:
                P.folder_name(text, what)
            assert str(refusal.value) == f"{text!r} is not a {what} folder name (one name, no path)"

def test_no_private_copies():
    for module in (E, F, U):
        assert [name for name in PRIVATE_COPIES if hasattr(module, name)] == [], module.__name__

def test_posix(tmp_path):
    # M2 Task 13: the absolute path with forward slashes, as M2's records and stages name files
    assert P.posix(str(tmp_path / "a" / "b.txt")) == os.path.abspath(tmp_path / "a" / "b.txt").replace("\\", "/")
    assert P.posix("D:/isaac/out/m2/scene") == "D:/isaac/out/m2/scene"
    assert os.path.isabs(P.posix("x")) and "\\" not in P.posix("x\\y")

def test_the_stage_writers_and_render_frames_hash_through_paths():
    # M2 Task 13 (carried from Task 9's review): draw_usd, scene_usd and render_frames hash files with
    # paths.sha256(paths.read_bytes(path)) and name them with paths.posix and paths.joined; none keeps a copy of those
    # helpers or imports hashlib
    for module in (D, U, RF):
        assert [name for name in ("_sha256", "_posix", "_joined", "hashlib") if hasattr(module, name)] == [], \
            module.__name__


# Beyond the brief's list: the rest of read_json's message and its cause, read_bytes' bytes, write_new's flush before
# fsync, encode's message for a file that is not JSON (the one intended change of behaviour), and the kind that each
# main's folder name check names.

def test_read_json_says_why_and_keeps_the_cause(tmp_path):
    for name, data, cause in (("a.json", b"{", json.JSONDecodeError), ("b.json", b'{"k": "\xff"}', UnicodeDecodeError)):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError) as refusal:
            P.read_json(str(path))
        assert type(refusal.value) is ValueError and str(refusal.value).startswith(f"{path}: not valid JSON (")
        assert isinstance(refusal.value.__cause__, cause)

def test_read_bytes_reads_the_file(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"\x00\xff\r\n")
    assert P.read_bytes(str(path)) == b"\x00\xff\r\n"

def test_write_new_flushes_before_fsync(tmp_path, monkeypatch):
    path, seen = tmp_path / "a.bin", []
    monkeypatch.setattr(os, "fsync", lambda fd: seen.append(path.read_bytes()))
    P.write_new(str(path), b"a")
    assert seen == [b"a"]                               # synced once, after the bytes left Python's buffer

def test_encode_names_a_file_that_is_not_json(tmp_path, monkeypatch):
    # since M2 encode decodes the bytes it read once (paths.decode_json), with the key named first
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    raw = tmp_path / "isx" / "m3" / "carryover" / "raw" / "synth" / "c000_f0000"
    raw.mkdir(parents=True)
    for name in ("raw.npz", "hdr.npy", "labels.json", "depth_flat.npy"):         # hdr.npy since M2 Task 14
        (raw / name).write_bytes(b"x")
    (raw / "flat.json").write_text('{"key": "c000_f0000", "draw": "c000_d00"}', encoding="utf-8")
    (raw / "meta.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError) as refusal:          # before M1's Task 8b: json's message alone, without the file
        E.encode_render(str(raw), {}, str(tmp_path / "enc"))
    assert str(refusal.value).startswith(f"c000_f0000: {raw / 'meta.json'}: not valid JSON (")
    (raw / "meta.json").write_text('{"key": "c000_f0000", "draw": "c000_d00"}', encoding="utf-8")
    manifest = f"{P.ISX_OUT}/m3/carryover/stages/synth/c000_d00/inset/manifest.json"     # the stage manifest
    os.makedirs(os.path.dirname(manifest))
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("{")
    with pytest.raises(SystemExit) as stop:
        E.main(["--dataset", "synth"])
    assert str(stop.value).startswith(f"c000_f0000: {manifest}: not valid JSON (")
    assert not os.path.exists(tmp_path / "enc")
    assert not os.path.exists(tmp_path / "isx" / "m3" / "carryover" / "encoded")

@pytest.mark.parametrize("main, flag, what", [(F.main, "--dataset", "dataset"), (U.main, "--scene", "scene")],
                         ids=["frame_ref", "scene_usd"])
def test_mains_name_their_kind(main, flag, what, capsys):
    with pytest.raises(SystemExit) as stop:             # argparse refuses a path as the name: exit status 2
        main([flag, "a/b"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.endswith(f"error: argument {flag}: 'a/b' is not a {what} folder name "
                                            "(one name, no path)\n")


# The final fix wave: the write guard and the refusal mark of the ROS 2 recordings.

def test_check_writable_accepts_only_the_output_places(tmp_path, monkeypatch):
    dataset = os.path.join(P.DATASETS_DIR, "gercekci-v2")
    monkeypatch.setattr(P, "CONFIRMED", {dataset})              # confirmed for reading, never a place to write
    readable = [os.path.join(P.SCENES_DIR, P.SCENE_ID, "isaac", "c000_f0000", "sem.png"),   # the frozen scene package
                os.path.join(P.PROJECT, "scripts", "isaac", "isaac", "c000_f0000", "sem.png"),  # scripts/isaac
                os.path.join(dataset, "frames", "c000", "f0000", "x.png"),                  # the datasets folder
                os.path.join(dataset, "config.json")]
    for path in readable:                                       # the read guard accepts them; nothing is opened
        assert P.check_allowed(path) == os.path.abspath(path)
    for path in readable + [str(tmp_path / "closed_labels" / "x.json")]:     # and a refused mark in an accepted place
        with pytest.raises(PermissionError):
            P.check_writable(path)
    for path in (os.path.join(P.OUT_DIR, "m1", "x.json"), os.path.join(P.ISX_OUT, "m1", "x.npz"), str(tmp_path / "a")):
        assert P.check_writable(path) == os.path.abspath(path)

def test_check_writable_reads_the_places_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))    # tmp_path is no longer a place to write
    assert P.check_writable(str(tmp_path / "out" / "LOG.md")) == str(tmp_path / "out" / "LOG.md")
    with pytest.raises(PermissionError):
        P.check_writable(str(tmp_path / "a.bin"))

def test_write_new_and_log_line_pass_the_write_guard(tmp_path, monkeypatch):
    seen, guard = [], P.check_writable
    monkeypatch.setattr(P, "check_writable", lambda path: seen.append(os.path.abspath(path)) or guard(path))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    P.write_new(str(tmp_path / "out" / "a.bin"), b"a")
    P.log_line("a line")
    assert seen == [str(tmp_path / "out" / "a.bin"), str(tmp_path / "out" / "LOG.md")]
    monkeypatch.setattr(P, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))
    with pytest.raises(PermissionError):                        # without the guard, the file is created
        P.write_new(str(tmp_path / "b.bin"), b"b")
    assert not (tmp_path / "b.bin").exists()

@pytest.mark.parametrize("guard", ["check_allowed", "check_writable"])
def test_the_ros2_recordings_are_a_refused_mark(tmp_path, guard):
    for path in (os.path.join(P.PROJECT, "work", "out", "cmp728", "ros2", "v5", "a.mcap"),
                 str(tmp_path / "cmp728" / "ros2" / "a.mcap")):  # refused by the mark even in an accepted place
        with pytest.raises(PermissionError, match=r"refused \(cmp728/ros2\)"):
            getattr(P, guard)(path)


# M2 Task 1: the guarded folder maker, the rename text and the byte helpers.

def test_make_folder_refuses_before_creating(tmp_path, monkeypatch):
    # the guards' places under PROJECT move into tmp_path and pytest's temp root moves out of it, so that a make_folder
    # that made a folder before its check would make it inside tmp_path, never in scripts/isaac or a CMP 728 folder
    project = tmp_path / "project"
    monkeypatch.setattr(paths, "PROJECT", str(project))
    monkeypatch.setattr(paths, "_CODE_DIR", str(project / "scripts" / "isaac"))
    monkeypatch.setattr(paths, "SCENES_DIR", str(project / "work" / "out" / "cmp728" / "sim3d" / "scenes"))
    monkeypatch.setattr(paths, "DATASETS_DIR", str(project / "work" / "out" / "cmp728" / "sim3d" / "datasets"))
    monkeypatch.setattr(paths, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))     # tmp_path is no longer a place to write
    monkeypatch.setattr(paths, "OUT_DIR", str(tmp_path / "out"))
    code = os.path.join(paths.PROJECT, "scripts", "isaac", "x")
    assert paths.check_allowed(code) == code                    # scripts/isaac is read, never written
    for bad in (code, os.path.join(paths.DATASETS_DIR, "x"), str(tmp_path / "out" / "cmp728" / "ros2" / "x")):
        assert bad.startswith(str(tmp_path) + os.sep)           # checked before make_folder runs
        with pytest.raises(PermissionError):
            paths.make_folder(bad)
        assert not os.path.exists(bad)
    assert os.path.isdir(paths.make_folder(str(tmp_path / "out" / "m2" / "a")))

def test_rename_text_and_byte_helpers(tmp_path):
    assert (paths.rename_text("D:/isaac/out/m2/raw")
            == "rename D:/isaac/out/m2/raw to D:/isaac/out/m2/raw.<YYYYmmdd-HHMM> first")
    assert paths.json_bytes({"a": [1, 2]}) == b'{\n "a": [\n  1,\n  2\n ]\n}\n'
    with pytest.raises(ValueError):
        paths.json_bytes({"a": float("nan")})
    a = np.arange(6, dtype=np.float16).reshape(2, 3)
    paths.write_new(str(tmp_path / "a.npy"), paths.npy_bytes(a))
    assert np.array_equal(paths.load_npy(str(tmp_path / "a.npy")), a)


# Beyond the brief's list: make_folder's value, parents and existing folders; json_bytes keeps M1's bytes and lets NaN
# through only when asked; the npz helpers; the loaders' read guard, their pickle refusal and their refusal of the
# other kind of numpy file.

def test_make_folder_returns_the_checked_path_and_makes_parents(tmp_path):
    folder = tmp_path / "a" / "b"
    assert paths.make_folder(str(folder)) == paths.check_writable(str(folder)) and folder.is_dir()
    assert paths.make_folder(str(folder)) == str(folder)              # an existing folder is accepted
    (tmp_path / "c").write_bytes(b"")
    with pytest.raises(FileExistsError):                              # a file is not a folder
        paths.make_folder(str(tmp_path / "c"))

def test_json_bytes_keeps_the_bytes_of_m1s_records():
    record = {"key": "c000_f0003", "pose": {"x": 1.5, "h": None}, "code": {"paths.py": "0" * 16}, "seconds": 2.25}
    assert paths.json_bytes(record) == (json.dumps(record, indent=1) + "\n").encode("utf-8")
    assert paths.json_bytes({"a": float("nan")}, allow_nan=True) == b'{\n "a": NaN\n}\n'

def test_npz_bytes_and_load_npz(tmp_path):
    arrays = {"rgba": np.arange(24, dtype=np.uint8).reshape(2, 3, 4), "depth": np.array([[np.inf, 2.5]], np.float32)}
    data = paths.npz_bytes(**arrays)
    with zipfile.ZipFile(io.BytesIO(data)) as z:                      # compressed, as np.savez_compressed writes
        assert [info.filename for info in z.infolist()] == ["rgba.npy", "depth.npy"]
        assert {info.compress_type for info in z.infolist()} == {zipfile.ZIP_DEFLATED}
    paths.write_new(str(tmp_path / "a.npz"), data)
    loaded = paths.load_npz(str(tmp_path / "a.npz"))
    assert list(loaded) == ["rgba", "depth"]
    for name, a in arrays.items():
        assert loaded[name].dtype == a.dtype and loaded[name].shape == a.shape
        assert loaded[name].tobytes() == a.tobytes()
    buf = io.BytesIO()
    np.save(buf, arrays["depth"])
    assert paths.npy_bytes(arrays["depth"]) == buf.getvalue()         # the bytes of M1's np.save

def test_the_loaders_pass_the_read_guard_and_refuse_what_they_cannot_return(tmp_path):
    for load in (paths.load_npy, paths.load_npz):                     # without the guard: FileNotFoundError
        with pytest.raises(PermissionError):
            load(str(tmp_path / "closed_labels" / "a.npy"))
    np.save(tmp_path / "objects.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):                                   # a pickle is never loaded
        paths.load_npy(str(tmp_path / "objects.npy"))
    paths.write_new(str(tmp_path / "a.npy"), paths.npy_bytes(np.zeros(2)))
    paths.write_new(str(tmp_path / "a.npz"), paths.npz_bytes(a=np.zeros(2)))
    with pytest.raises(ValueError, match="a.npz"):
        paths.load_npy(str(tmp_path / "a.npz"))
    with pytest.raises(ValueError, match="a.npy"):
        paths.load_npz(str(tmp_path / "a.npy"))


# M2 Task 9, fix round 1: the bytes decoders, the sha256 of bytes, the plain-name rule and the joiner live in paths
# only, and the loaders are read_bytes and the decoder of their kind.

def test_one_copy_of_the_decoders_and_the_name_helpers():
    # encode, compare and render_frames call these in paths and keep no copy; decode_png stays in encode, since paths
    # does not import cv2
    copies = ("decode_json", "decode_npy", "decode_npz", "_np_bytes", "_np_load", "sha256", "_sha256", "PLAIN",
              "is_plain", "joined", "_joined")
    for module in (E, K, RF):
        assert [name for name in copies if hasattr(module, name)] == [], module.__name__
    assert hasattr(E, "decode_png") and not hasattr(P, "decode_png") and not hasattr(P, "_np_load")


def test_the_loaders_read_once_and_decode_with_the_decoders(tmp_path, monkeypatch):
    # read_json, load_npy and load_npz each read their file once through read_bytes and hand those bytes, with the
    # path as the file's name, to decode_json, decode_npy and decode_npz
    files = {"a.json": P.json_bytes({"k": [1, 2]}), "a.npy": P.npy_bytes(np.arange(3)),
             "a.npz": P.npz_bytes(a=np.arange(3))}
    for name, data in files.items():
        P.write_new(str(tmp_path / name), data)
    calls, read_bytes = [], P.read_bytes
    monkeypatch.setattr(P, "read_bytes", lambda path: calls.append(("read_bytes", path)) or read_bytes(path))
    for decoder in ("decode_json", "decode_npy", "decode_npz"):
        decode = getattr(P, decoder)
        monkeypatch.setattr(P, decoder, lambda data, name, decoder=decoder, decode=decode:
                            calls.append((decoder, data, name)) or decode(data, name))
    assert P.read_json(str(tmp_path / "a.json")) == {"k": [1, 2]}
    assert P.load_npy(str(tmp_path / "a.npy")).tolist() == [0, 1, 2]
    assert P.load_npz(str(tmp_path / "a.npz"))["a"].tolist() == [0, 1, 2]
    expected = []
    for name, decoder in (("a.json", "decode_json"), ("a.npy", "decode_npy"), ("a.npz", "decode_npz")):
        path = str(tmp_path / name)
        expected += [("read_bytes", path), (decoder, files[name], path)]
    assert calls == expected


def test_the_decoders_name_the_file_of_bytes_numpy_cannot_read():
    data = P.npz_bytes(a=np.arange(3))
    for decode, bad, name in ((P.decode_npy, b"", "d.npy"), (P.decode_npy, P.npy_bytes(np.arange(3))[:20], "d.npy"),
                              (P.decode_npz, data[:30], "r.npz"), (P.decode_npz, b"", "r.npz")):
        with pytest.raises(ValueError, match=rf"^{name}: numpy cannot read it \(") as refusal:
            decode(bad, name)
        assert refusal.value.__cause__ is not None              # chained from numpy's, zipfile's or zlib's error


def test_sha256_joined_and_is_plain():
    assert P.sha256(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert [P.joined(items) for items in (["a"], ["a", "b"], ["a", "b", "c"])] == ["a", "a and b", "a, b and c"]
    for text in ("c000_f0000", "c052_d09", "gercekci-v2", "target", "A-Z_09"):
        assert P.is_plain(text), text
    for text in ("", "../x", "a/b", "a\\b", "C:/x", ".", "..", "a.b", "a b", "a\n", None, 5, b"c000"):
        assert not P.is_plain(text), repr(text)


def test_roots(tmp_path, monkeypatch):
    # M3 Task 1: the milestone and variant roots that replace the hard-wired m2 folders
    monkeypatch.setattr(paths, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(paths, "ISX_OUT", "D:/isaac/out")
    assert paths.MILESTONE == "m3" and paths.VARIANTS == ("carryover", "full")
    assert paths.milestone_out() == os.path.join(str(tmp_path / "out"), "m3")
    assert paths.milestone_out("m1") == os.path.join(str(tmp_path / "out"), "m1")
    assert paths.milestone_isx() == "D:/isaac/out/m3" and paths.milestone_isx("m2") == "D:/isaac/out/m2"
    assert paths.run_folder("stages", "ds", "carryover") == "D:/isaac/out/m3/carryover/stages/ds"
    assert paths.run_folder("encoded", "ds", "full") == "D:/isaac/out/m3/full/encoded/ds"
    assert paths.run_folder("raw", "ds", None, "m2") == "D:/isaac/out/m2/raw/ds"
    assert paths.run_folder("stages", "ds", None, "m1") == "D:/isaac/out/m1/stages/ds"
    assert paths.frames_json("ds") == os.path.join(str(tmp_path / "out"), "m3", "ds", "frames.json")
    assert paths.frames_json("ds", "m2") == os.path.join(str(tmp_path / "out"), "m2", "ds", "frames.json")
    assert paths.report_folder("ds", "full") == os.path.join(str(tmp_path / "out"), "m3", "ds", "full", "report")
    assert paths.report_folder("ds", None, "m2") == os.path.join(str(tmp_path / "out"), "m2", "ds", "report")
    for bad in (("stages", "ds", None), ("stages", "ds", "other"), ("cache", "ds", "full"), ("raw", "../x", "full"),
                ("raw", "ds", "full", "m2"), ("raw", "ds", "full", "M3"), ("raw", "ds", "full", "m1")):
        with pytest.raises(ValueError):
            paths.run_folder(*bad)
    for bad in (("ds", None), ("ds", "other"), ("../x", "full"), ("ds", "full", "m2"), ("ds", None, "x3")):
        with pytest.raises(ValueError):
            paths.report_folder(*bad)
    for bad in ("M3", "m", "3", "m3a", ""):
        with pytest.raises(ValueError):
            paths.milestone_out(bad)
        with pytest.raises(ValueError):
            paths.frames_json("ds", bad)
