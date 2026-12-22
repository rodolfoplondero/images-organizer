"""Tests for organizer.core with a fake face detector (no model needed).

Each test image is a 128x128 picture filled with a background colour. Row 0 encodes
its faces: pixel i = (person id, face size, x) and row 1 pixel i = (y, salt, 0).
The fake detector turns person id into a fixed embedding, so identities are known.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from organizer.core import Face, Library, name_date, read_dates, read_taken

DIM = 16
SIDE = 128
FaceSpec = tuple[int, int, int, int]  # person id, size, x, y


def person_embedding(pid: int, jitter: int = 0) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[pid % DIM] = 1.0
    v[(pid + 5) % DIM] = 0.05 * (jitter % 3)  # small variation per photo
    return v / np.linalg.norm(v)


def fake_detect(img: Image.Image) -> list[Face]:
    faces = []
    for i in range(SIDE):
        pid, size, x = img.getpixel((i, 0))
        if pid == 0 or pid >= 200:
            break
        y, salt, _ = img.getpixel((i, 1))
        faces.append(Face((float(x), float(y), float(x + size), float(y + size)), 0.9, person_embedding(pid, salt)))
    return faces


def skin(pid: int) -> tuple[int, int, int]:
    return ((pid * 97) % 200 + 40, (pid * 53) % 200 + 40, (pid * 31) % 200 + 40)


def make_photo(
    folder: Path, name: str, faces: list[FaceSpec], salt: int, bg=(200, 120, 60), taken: str = "", hidden=()
) -> Path:
    """Fake photo: faces are painted where they are (so the picture changes with the pose)
    and encoded in the first rows for fake_detect. ``hidden`` faces are painted but not found."""
    img = Image.new("RGB", (SIDE, SIDE), bg)
    for pid, size, x, y in [*faces, *hidden]:
        img.paste(skin(pid), (x, max(y, 3), min(x + size, SIDE - 2), min(y + size, SIDE - 2)))
    for i, (pid, size, x, y) in enumerate(faces):
        img.putpixel((i, 0), (pid, size, x))
        img.putpixel((i, 1), (y, salt % 250, 0))
    img.putpixel((len(faces), 0), (250, 0, 0))  # end marker
    img.putpixel((SIDE - 1, SIDE - 1), (salt % 250, 0, 0))  # unique content
    path = folder / name
    exif = Image.Exif()
    if taken:
        exif[306] = taken
    img.save(path, "PNG", exif=exif)
    return path


LEFT, RIGHT = 10, 80
BLUE, ORANGE, GREEN, GREY = (40, 60, 200), (220, 140, 40), (40, 180, 70), (128, 128, 128)


@pytest.fixture
def party(tmp_path: Path) -> Path:
    # Burst: Ana (1) left + Bia (2) right, blue room. Names interleave with other photos.
    make_photo(tmp_path, "b1.png", [(1, 30, LEFT, 40), (2, 30, RIGHT, 40)], 1, BLUE)
    make_photo(tmp_path, "d1.png", [(1, 30, LEFT + 2, 41), (2, 30, RIGHT + 1, 40)], 2, BLUE)
    make_photo(tmp_path, "f1.png", [(1, 31, LEFT, 39), (2, 29, RIGHT, 41)], 3, BLUE)
    # Same two people swapped, same room: only the pose tells them apart.
    make_photo(tmp_path, "c1.png", [(2, 30, LEFT, 40), (1, 30, RIGHT, 40)], 4, BLUE)
    make_photo(tmp_path, "e1.png", [(2, 30, LEFT + 1, 40), (1, 30, RIGHT, 42)], 5, BLUE)
    # Ana alone, green room.
    make_photo(tmp_path, "a1.png", [(1, 50, 40, 30)], 6, GREEN)
    make_photo(tmp_path, "g1.png", [(1, 52, 42, 30)], 7, GREEN)
    # Leftovers: a stranger seen once, and the cake.
    make_photo(tmp_path, "h1.png", [(9, 40, 40, 40)], 8, GREY)
    make_photo(tmp_path, "cake.png", [], 9, GREY)
    return tmp_path


def open_lib(folder: Path) -> Library:
    lib = Library(folder)
    lib.scan()
    lib.analyze(fake_detect)
    return lib


def order(lib: Library, proposal=None) -> list[str]:
    proposal = proposal or lib.propose()
    return [lib.photos[k].original for k in proposal.keys]


def keys_of(lib: Library, *originals: str) -> list[str]:
    by_name = {p.original: k for k, p in lib.photos.items()}
    return [by_name[o] for o in originals]


def contiguous(seq: list[str], members: set[str]) -> bool:
    spots = [i for i, x in enumerate(seq) if x in members]
    return spots == list(range(spots[0], spots[0] + len(members)))


def names_on_disk(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir() if p.is_file()}


def test_burst_and_swapped_pose_each_stay_together(party: Path):
    seq = order(open_lib(party))
    assert len(seq) == 9
    assert contiguous(seq, {"b1.png", "d1.png", "f1.png"})  # same pose
    assert contiguous(seq, {"c1.png", "e1.png"})  # same people, places swapped: own run
    assert contiguous(seq, {"a1.png", "g1.png"})
    assert seq[-2:] == ["h1.png", "cake.png"]  # unknown faces, then no face


def test_order_is_deterministic(party: Path):
    first = order(open_lib(party))
    for threshold in (0.5, 0.55):
        assert order(open_lib(party), open_lib(party).propose(threshold)) == first


def test_marks_show_recognized_people(party: Path):
    lib = open_lib(party)
    marks = lib.propose().marks
    assert marks[keys_of(lib, "c1.png")[0]] == [(0, 2), (1, 1)]  # Ana (P1) is seen most
    assert marks[keys_of(lib, "h1.png")[0]] == []


def test_exif_date_is_read_from_png(tmp_path: Path):
    make_photo(tmp_path, "x.png", [], 1, taken="2026:05:01 10:02:00")
    assert read_taken(tmp_path / "x.png") == "2026:05:01 10:02:00"


def test_apply_renames_in_order_and_reopen_has_nothing_left(party: Path):
    lib = open_lib(party)
    before = len(names_on_disk(party))
    proposal = lib.propose()
    assert lib.apply(lib.plan(proposal.sequence())) == 9
    files = sorted(names_on_disk(party))
    assert len(files) == before
    assert [f.split("__", 1)[1] for f in files] == order(lib, proposal)
    lib2 = Library(party)
    lib2.scan()
    assert not lib2.pending_analysis()
    assert lib2.plan(lib2.propose().sequence()).items == []


def test_manual_order_survives_slider_and_reopen_and_undo(party: Path):
    lib = open_lib(party)
    suggested = lib.propose().keys
    custom = list(reversed(suggested))
    lib.set_order(custom)
    assert lib.propose(0.4).keys == custom
    lib2 = Library(party)
    lib2.scan()
    assert lib2.propose().keys == custom and lib2.propose().manual
    assert lib2.undo() == 1
    assert lib2.propose().keys == suggested


def test_reset_order_can_be_undone(party: Path):
    lib = open_lib(party)
    custom = list(reversed(lib.propose().keys))
    lib.set_order(custom)
    lib.reset_order()
    assert not lib.propose().manual
    lib.undo()
    assert lib.propose().keys == custom


def test_new_photo_goes_next_to_its_most_similar(party: Path):
    lib = open_lib(party)
    lib.set_order(lib.propose().keys)
    make_photo(party, "z1.png", [(2, 30, LEFT, 40), (1, 30, RIGHT, 41)], 20, BLUE)  # swapped pose again
    lib.scan()
    lib.analyze(fake_detect)
    seq = order(lib)
    assert contiguous(seq, {"c1.png", "e1.png", "z1.png"})


def test_undo_and_restore(party: Path):
    lib = open_lib(party)
    original = names_on_disk(party)
    lib.apply(lib.plan(lib.propose().sequence()))
    lib.set_order(list(reversed(lib.propose().keys)))
    lib.apply(lib.plan(lib.propose().sequence()))
    assert lib.undo() > 0  # renames
    assert lib.undo() == 1  # the order
    assert lib.undo() == 9
    assert names_on_disk(party) == original
    lib.apply(lib.plan(lib.propose().sequence()))
    lib2 = Library(party)  # restore on a freshly opened folder
    lib2.apply(lib2.restore_plan())
    assert names_on_disk(party) == original


def test_old_state_keeps_renames_and_drops_group_corrections(party: Path):
    lib = open_lib(party)
    os.rename(party / "a1.png", party / "pessoa_01__a1.png")
    state = json.loads(lib.state_path.read_text(encoding="utf-8"))
    state["version"] = 1
    state["links"] = [keys_of(lib, "a1.png", "cake.png")]
    state["photos"][keys_of(lib, "a1.png")[0]]["current"] = "pessoa_01__a1.png"
    state["history"] = [
        {"status": "done", "renames": [["a1.png", "pessoa_01__a1.png"]]},
        {"type": "constraints", "status": "done", "links": [], "cannot": {}},
    ]
    lib.state_path.write_text(json.dumps(state), encoding="utf-8")

    old = Library(party)
    old.scan()
    assert len(old.history) == 1
    targets = {it.dst.split("__", 1)[1] for it in old.plan(old.propose().sequence()).items}
    assert "a1.png" in targets and not any(t.startswith("pessoa_") for t in targets)
    assert old.undo() == 1
    assert "a1.png" in names_on_disk(party)


def test_failed_rename_midway_is_recovered(party: Path, monkeypatch):
    lib = open_lib(party)
    plan = lib.plan(lib.propose().sequence())
    real_rename = os.rename
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:
            raise PermissionError("photo open in another program")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(PermissionError):
        lib.apply(plan)
    monkeypatch.setattr(os, "rename", real_rename)

    lib.recover()
    lib.scan()
    files = names_on_disk(party)
    assert not any(n.startswith(".~tmp~") for n in files)
    assert len(lib.photos) == len(files)  # every photo still visible to the app
    assert lib.undo() == 2  # the two files renamed before the failure go back
    assert names_on_disk(party) == {it.src for it in plan.items}


def test_recovers_interrupted_rename(party: Path):
    lib = open_lib(party)
    plan = lib.plan(lib.propose().sequence())
    lib.history.append({"status": "pending", "renames": [[it.src, it.dst] for it in plan.items]})
    lib.save()
    first = plan.items[0]
    os.rename(party / first.src, party / f".~tmp~0~{first.dst}")  # crash after phase 1 of one file

    lib2 = Library(party)
    lib2.scan()
    assert first.dst in names_on_disk(party)
    assert not any(n.startswith(".~tmp~") for n in names_on_disk(party))
    assert len(lib2.photos) == len(lib.photos)


def test_original_names_that_look_prefixed(tmp_path: Path):
    make_photo(tmp_path, "0009__x.png", [(1, 30, 10, 10)], 1)
    make_photo(tmp_path, "IMG__2.png", [(1, 30, 12, 10)], 2)
    lib = open_lib(tmp_path)
    lib.apply(lib.plan(lib.propose().sequence()))
    assert names_on_disk(tmp_path) == {"0001__0009__x.png", "0002__IMG__2.png"}
    lib.apply(lib.restore_plan())
    assert names_on_disk(tmp_path) == {"0009__x.png", "IMG__2.png"}


def test_duplicate_content_is_skipped(tmp_path: Path):
    make_photo(tmp_path, "one.png", [(1, 30, 10, 10)], 1)
    make_photo(tmp_path, "copy.png", [(1, 30, 10, 10)], 1)
    lib = Library(tmp_path)
    lib.scan()
    assert len(lib.photos) == 1
    assert len(lib.duplicates) == 1


def test_applied_order_is_kept_on_reopen_and_with_new_photos(party: Path):
    lib = open_lib(party)
    proposal = lib.propose(0.4)
    lib.apply(lib.plan(proposal.sequence()), order=proposal.keys)
    lib2 = Library(party)
    lib2.scan()
    assert lib2.propose().keys == proposal.keys
    assert lib2.plan(lib2.propose().sequence()).items == []
    make_photo(party, "z1.png", [(2, 30, LEFT, 40), (1, 30, RIGHT, 41)], 20, BLUE)
    lib2.scan()
    lib2.analyze(fake_detect)
    seq = order(lib2)
    assert contiguous(seq, {"c1.png", "e1.png", "z1.png"})
    assert [k for k in lib2.propose().keys if k in proposal.keys] == proposal.keys  # nothing reshuffled


def test_undo_apply_forgets_its_order(party: Path):
    lib = open_lib(party)
    proposal = lib.propose()
    lib.apply(lib.plan(proposal.sequence()), order=proposal.keys)
    assert lib.order == proposal.keys
    lib.undo()
    assert lib.order is None


def test_face_turned_away_joins_its_look_alike(party: Path):
    # Same green room as Ana's photos, but her face was not found.
    make_photo(party, "a2.png", [], 30, GREEN, hidden=[(1, 51, 41, 30)])
    seq = order(open_lib(party))
    assert seq.index("a2.png") - 1 in (seq.index("a1.png"), seq.index("g1.png"))
    assert seq[-2:] == ["h1.png", "cake.png"]


def test_take_with_a_missed_face_stays_in_its_burst(party: Path):
    # Same burst picture, but Bia's face was not found in this take.
    make_photo(party, "b2.png", [(1, 30, LEFT + 1, 40)], 31, BLUE, hidden=[(2, 30, RIGHT, 40)])
    seq = order(open_lib(party))
    assert contiguous(seq, {"b1.png", "d1.png", "f1.png", "b2.png"})


def test_move_block_lands_at_the_asked_position():
    from organizer.core import move_block

    keys = [f"k{i}" for i in range(1, 11)]
    assert move_block(keys, {"k8"}, 2).index("k8") == 1  # backward
    assert move_block(keys, {"k2"}, 8).index("k2") == 7  # forward
    moved = move_block(keys, {"k9", "k3"}, 5)
    assert moved[4:6] == ["k3", "k9"] and len(moved) == 10  # block keeps its order
    assert move_block(keys, {"k1"}, 99)[-1] == "k1"
    assert move_block(keys, {"k5"}, 0)[0] == "k5"


# ------------------------------------------------------------- dates for Google Fotos


def make_jpeg(folder: Path, name: str, seed: int, orientation: int = 0, taken: str = "") -> Path:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    if taken:
        exif.get_ifd(0x8769)[36867] = taken
    path = folder / name
    img.save(path, "JPEG", quality=90, exif=exif.tobytes())
    return path


def pixels(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


@pytest.fixture
def jpegs(tmp_path: Path) -> Path:
    make_jpeg(tmp_path, "IMG-20260726-WA0003.jpg", 1)  # WhatsApp: no EXIF at all
    make_jpeg(tmp_path, "IMG-20260726-WA0001.jpg", 2)
    make_jpeg(tmp_path, "camera.jpg", 3, orientation=6, taken="2026:07:26 18:30:00")
    make_photo(tmp_path, "screen.png", [], 4)  # PNG: only the file date can change
    return tmp_path


def open_plain(folder: Path) -> Library:
    lib = Library(folder)
    lib.scan()
    lib.analyze(lambda img: [])
    return lib


def test_name_date_and_first_date(jpegs: Path):
    assert name_date("IMG-20260726-WA0003.jpg").day == 26
    assert name_date("0001__IMG-20260726-WA0003.jpg").day == 26
    assert name_date("camera.jpg") is None
    assert open_plain(jpegs).first_date().strftime("%Y-%m-%d %H:%M") == "2026-07-26 00:00"


def test_dates_follow_the_order_lossless_and_keep_orientation(jpegs: Path):
    from datetime import datetime

    lib = open_plain(jpegs)
    keys = list(reversed(lib.propose().keys))
    before = {k: pixels(jpegs / lib.photos[k].current) for k in keys}
    width = 4
    lib.apply(
        lib.plan({k: f"{n:0{width}d}" for n, k in enumerate(keys, 1)}), order=keys, start=datetime(2026, 7, 26, 15, 0)
    )
    assert lib.dates_written == (3, 1)
    paths = [jpegs / lib.photos[k].current for k in keys]
    taken = [read_dates(p)["36867"] for p in paths if p.suffix == ".jpg"]
    assert taken == sorted(taken) and taken[0].startswith("2026:07:26 15:00")
    mtimes = [p.stat().st_mtime for p in paths]
    assert mtimes == sorted(mtimes) and len(set(mtimes)) == len(mtimes)
    for k in keys:
        assert np.array_equal(pixels(jpegs / lib.photos[k].current), before[k])  # image data untouched
    camera = next(p for p in paths if "camera" in p.name)
    with Image.open(camera) as img:
        assert img.getexif().get(0x0112) == 6


def test_rescan_after_dates_keeps_keys_and_undo_restores(jpegs: Path):
    from datetime import datetime

    lib = open_plain(jpegs)
    keys = lib.propose().keys
    lib.apply(lib.plan({}), order=keys, start=datetime(2026, 1, 2, 3, 4, 5))
    for p in jpegs.glob("*.jpg"):
        os.utime(p, (1_000_000, 1_000_000))  # e.g. copied by a sync tool: forces a full hash
    lib2 = Library(jpegs)
    lib2.scan()
    assert set(lib2.photos) == set(keys) and not lib2.pending_analysis()
    assert lib2.undo() == len(keys)
    wa = read_dates(jpegs / "IMG-20260726-WA0001.jpg")
    assert wa == {"306": None, "36867": None, "36868": None}  # had none, has none again
    assert read_dates(jpegs / "camera.jpg")["36867"] == "2026:07:26 18:30:00"
    lib3 = Library(jpegs)
    lib3.scan()
    assert set(lib3.photos) == set(keys) and not lib3.can_undo()
