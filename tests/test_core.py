"""Tests for organizer.core with a fake face detector (no model needed).

Each test image encodes its faces in its pixels: pixel i = (person id, face size, 0).
The fake detector turns person id into a fixed embedding, so identities are known.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from organizer.core import NO_FACE, OTHERS, Face, Library, sanitize_name

DIM = 16


def person_embedding(pid: int, jitter: int = 0) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[pid % DIM] = 1.0
    v[(pid + 5) % DIM] = 0.05 * (jitter % 3)  # small variation per photo
    return v / np.linalg.norm(v)


def fake_detect(img: Image.Image) -> list[Face]:
    faces = []
    for x in range(img.width):
        pid, size, jitter = img.getpixel((x, 0))
        if pid == 0:
            continue
        faces.append(Face((0.0, 0.0, float(size), float(size)), 0.9, person_embedding(pid, jitter)))
    return faces


def make_photo(folder: Path, name: str, faces: list[tuple[int, int]], salt: int = 0) -> Path:
    """faces = [(person id, size), ...]; salt makes the file content unique."""
    pixels = [(pid, size, salt % 250) for pid, size in faces] or [(0, 0, salt % 250)]
    img = Image.new("RGB", (len(pixels), 1))
    for x, px in enumerate(pixels):
        img.putpixel((x, 0), px)
    path = folder / name
    img.save(path, "PNG")
    return path


@pytest.fixture
def party(tmp_path: Path) -> Path:
    # Person 1: 4 photos, person 2: 3 photos, person 3: once (stranger), cake: no face.
    make_photo(tmp_path, "a1.png", [(1, 100)], 1)
    make_photo(tmp_path, "a2.png", [(1, 90)], 2)
    make_photo(tmp_path, "a3.png", [(1, 80)], 3)
    make_photo(tmp_path, "b1.png", [(2, 100)], 4)
    make_photo(tmp_path, "b2.png", [(2, 70)], 5)
    make_photo(tmp_path, "group.png", [(2, 120), (1, 60)], 6)  # person 2 is the biggest face
    make_photo(tmp_path, "stranger_front.png", [(3, 200), (1, 50)], 7)  # stranger is biggest
    make_photo(tmp_path, "cake.png", [], 8)
    make_photo(tmp_path, "lonely.png", [(4, 100)], 9)  # only face appears once
    return tmp_path


def open_lib(folder: Path) -> Library:
    lib = Library(folder)
    lib.scan()
    lib.analyze(fake_detect)
    return lib


def labels_by_original(lib: Library, assignment) -> dict[str, str]:
    return {lib.photos[k].original: a.label for k, a in assignment.items()}


def names_on_disk(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir() if p.is_file()}


def test_propose_groups_by_person(party: Path):
    lib = open_lib(party)
    labels = labels_by_original(lib, lib.propose())
    assert labels["a1.png"] == labels["a2.png"] == labels["a3.png"] == "pessoa_01"
    assert labels["b1.png"] == labels["b2.png"] == "pessoa_02"
    assert labels["group.png"] == "pessoa_02"  # largest face wins
    assert labels["stranger_front.png"] == "pessoa_01"  # stranger is a one-off, next face counts
    assert labels["cake.png"] == NO_FACE
    assert labels["lonely.png"] == OTHERS


def test_apply_renames_in_place_without_copies(party: Path):
    lib = open_lib(party)
    before = len(names_on_disk(party))
    assignment = lib.propose()
    plan = lib.plan(assignment)
    assert not plan.conflicts
    lib.apply(plan, assignment)
    files = names_on_disk(party)
    assert len(files) == before  # nothing duplicated
    assert "pessoa_01__a1.png" in files
    assert "sem_rosto__cake.png" in files
    assert "outros__lonely.png" in files


def test_reopen_reads_groups_and_reuses_cache(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)

    lib2 = Library(party)
    lib2.scan()
    assert lib2.pending_analysis() == []  # embeddings found by content hash
    assert lib2.plan(lib2.propose()).items == []  # same proposal: nothing to rename


def test_naming_groups_and_merge_by_same_name(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)

    current = lib.propose()
    plan = lib.plan(current, {"pessoa_01": "Maria", "pessoa_02": "  maria  "})
    lib.apply(plan, current)
    files = names_on_disk(party)
    assert "Maria__a1.png" in files
    assert "Maria__b1.png" in files  # merged, spelled like the first name
    assert not any(f.startswith("pessoa_") for f in files)


def test_named_groups_locked_on_recluster_and_new_photo_joins(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    a = lib.propose()
    lib.apply(lib.plan(a, {"pessoa_01": "Ana"}), a)

    make_photo(party, "a_new.png", [(1, 100)], 30)
    lib = open_lib(party)
    strict = lib.propose(threshold=0.01)
    labels = labels_by_original(lib, strict)
    assert labels["a1.png"] == "Ana"
    assert labels["a_new.png"] == "Ana"


def test_stable_numbers_when_new_group_appears(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)

    for i in range(5):  # person 5 now has more photos than anyone
        make_photo(party, f"c{i}.png", [(5, 100)], 40 + i)
    lib = open_lib(party)
    labels = labels_by_original(lib, lib.propose())
    assert labels["a1.png"] == "pessoa_01"
    assert labels["b1.png"] == "pessoa_02"
    assert labels["c0.png"] == "pessoa_03"


def test_undo_and_restore(party: Path):
    original = names_on_disk(party)
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    a = lib.propose()
    lib.apply(lib.plan(a, {"pessoa_02": "Joao"}), a)

    assert lib.undo() > 0
    assert "pessoa_02__b1.png" in names_on_disk(party)
    lib.apply(lib.restore_plan())
    assert names_on_disk(party) == original
    assert lib.undo() > 0  # restore itself can be undone
    assert "pessoa_02__b1.png" in names_on_disk(party)


def test_undo_and_restore_on_freshly_reopened_folder(party: Path):
    original = names_on_disk(party)
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)

    reopened = Library(party)  # app restarted: no scan yet
    assert reopened.undo() == len(original)
    assert names_on_disk(party) == original

    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    reopened = Library(party)
    reopened.apply(reopened.restore_plan())
    assert names_on_disk(party) == original


def test_failed_rename_midway_is_recovered(party: Path, monkeypatch):
    lib = open_lib(party)
    a = lib.propose()
    plan = lib.plan(a)
    real_rename = os.rename
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == 3:
            raise PermissionError("photo open in another program")
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky)
    with pytest.raises(PermissionError):
        lib.apply(plan, a)
    monkeypatch.setattr(os, "rename", real_rename)

    lib.recover()
    lib.scan()
    files = names_on_disk(party)
    assert not any(n.startswith(".~tmp~") for n in files)
    assert len(lib.photos) == len(files)  # every photo still visible to the app
    assert lib.undo() == 2  # the two files renamed before the failure go back
    assert names_on_disk(party) == {it.src for it in plan.items}


def keys_of(lib: Library, *originals: str) -> list[str]:
    wanted = set(originals)
    return [k for k, p in lib.photos.items() if p.original in wanted]


def group_keys(lib: Library, assignment, label: str) -> list[str]:
    return [k for k, a in assignment.items() if a.label == label]


def test_merge_groups_survives_slider_and_reopen(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.link(group_keys(lib, a, "pessoa_01") + group_keys(lib, a, "pessoa_02"))
    for threshold in (0.01, 0.55, 0.9):
        labels = labels_by_original(lib, lib.propose(threshold))
        assert labels["a1.png"] == labels["b1.png"] == labels["group.png"] == "pessoa_01"

    reopened = open_lib(party)
    labels = labels_by_original(reopened, reopened.propose(0.01))
    assert labels["a1.png"] == labels["b1.png"] == "pessoa_01"


def test_merge_with_named_group_takes_the_name(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a, {"pessoa_02": "Bia"}), a)
    a = lib.propose()
    lib.link(group_keys(lib, a, "pessoa_01") + group_keys(lib, a, "Bia"))
    labels = labels_by_original(lib, lib.propose())
    assert labels["a1.png"] == labels["b1.png"] == "Bia"


def test_take_photo_out_of_group(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    p1 = group_keys(lib, a, "pessoa_01")
    p2 = group_keys(lib, a, "pessoa_02")
    lib.separate(keys_of(lib, "a3.png"), p1)
    lib.separate(keys_of(lib, "group.png"), p2)
    for threshold in (0.3, 0.55, 0.9):
        labels = labels_by_original(lib, lib.propose(threshold))
        assert labels["a3.png"] == OTHERS  # its only face is the group it left
        assert labels["group.png"] == "pessoa_01"  # its second face decides now
        assert labels["a1.png"] == "pessoa_01"


def test_move_photo_to_another_group(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.move(keys_of(lib, "a3.png"), group_keys(lib, a, "pessoa_01"), group_keys(lib, a, "pessoa_02"))
    labels = labels_by_original(lib, lib.propose(0.01))
    assert labels["a3.png"] == "pessoa_02"
    assert labels["a1.png"] == "pessoa_01"


def test_move_photo_out_of_named_group(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    a = lib.propose()
    lib.apply(lib.plan(a, {"pessoa_01": "Ana"}), a)

    a = lib.propose()
    lib.move(keys_of(lib, "a3.png"), group_keys(lib, a, "Ana"), group_keys(lib, a, "pessoa_02"))
    a = lib.propose()
    labels = labels_by_original(lib, a)
    assert labels["a3.png"] == labels["b1.png"] == "pessoa_02"
    assert labels["a1.png"] == "Ana"

    lib.apply(lib.plan(a), a)
    reopened = open_lib(party)
    labels = labels_by_original(reopened, reopened.propose(0.01))
    assert labels["a3.png"] == labels["b1.png"] == "pessoa_02"
    assert labels["a1.png"] == "Ana"


def test_move_from_named_group_into_small_named_group(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    a = lib.propose()
    lib.apply(lib.plan(a, {"pessoa_01": "Ana", "pessoa_02": "Zeca"}), a)
    a = lib.propose()
    lib.separate(keys_of(lib, "b1.png", "b2.png"), group_keys(lib, a, "Zeca"))  # Zeca keeps 1 photo
    a = lib.propose()
    lib.apply(lib.plan(a), a)

    a = lib.propose()
    zeca = group_keys(lib, a, "Zeca")
    assert len(zeca) == 1
    lib.move(keys_of(lib, "a3.png"), group_keys(lib, a, "Ana"), zeca)
    labels = labels_by_original(lib, lib.propose())
    assert labels["a3.png"] == "Zeca"  # "Ana" would win the alphabetical tie without the fix
    assert labels["a1.png"] == "Ana"


def test_linking_one_off_photos_makes_a_new_group(party: Path):
    make_photo(party, "lonely2.png", [(6, 100)], 50)
    lib = open_lib(party)
    lib.link(keys_of(lib, "lonely.png", "lonely2.png"))
    labels = labels_by_original(lib, lib.propose())
    assert labels["lonely.png"] == labels["lonely2.png"] == "pessoa_03"


def test_undo_manual_correction_and_link_overrides_separate(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    p1 = group_keys(lib, a, "pessoa_01")
    lib.separate(keys_of(lib, "a3.png"), p1)
    assert labels_by_original(lib, lib.propose())["a3.png"] == OTHERS
    assert lib.undo() == 1
    assert labels_by_original(lib, lib.propose())["a3.png"] == "pessoa_01"

    lib.separate(keys_of(lib, "a3.png"), p1)
    lib.link(keys_of(lib, "a3.png", "a1.png"))  # user changed their mind
    assert labels_by_original(lib, lib.propose())["a3.png"] == "pessoa_01"


def test_original_names_that_look_prefixed(tmp_path: Path):
    make_photo(tmp_path, "pessoa_09__x.png", [(1, 100)], 1)
    make_photo(tmp_path, "IMG__2.png", [(1, 90)], 2)
    lib = open_lib(tmp_path)
    assert all(p.label is None for p in lib.photos.values())
    a = lib.propose()
    lib.apply(lib.plan(a), a)
    assert names_on_disk(tmp_path) == {"pessoa_01__pessoa_09__x.png", "pessoa_01__IMG__2.png"}
    lib.apply(lib.restore_plan())
    assert names_on_disk(tmp_path) == {"pessoa_09__x.png", "IMG__2.png"}


def test_recovers_interrupted_rename(party: Path):
    lib = open_lib(party)
    a = lib.propose()
    plan = lib.plan(a)
    lib.history.append({"status": "pending", "renames": [[it.src, it.dst] for it in plan.items]})
    lib.save()
    first = plan.items[0]
    os.rename(party / first.src, party / f".~tmp~0~{first.dst}")  # crash after phase 1 of one file

    lib2 = Library(party)
    lib2.scan()
    assert first.dst in names_on_disk(party)
    assert not any(n.startswith(".~tmp~") for n in names_on_disk(party))
    assert len(lib2.photos) == len(lib.photos)


def test_duplicate_content_is_skipped(tmp_path: Path):
    make_photo(tmp_path, "one.png", [(1, 100)], 1)
    make_photo(tmp_path, "copy.png", [(1, 100)], 1)
    lib = Library(tmp_path)
    lib.scan()
    assert len(lib.photos) == 1
    assert len(lib.duplicates) == 1


def test_sanitize_and_reserved_names(party: Path):
    assert sanitize_name(' Jo:ão / "Tia" . ') == "João Tia"
    lib = open_lib(party)
    a = lib.propose()
    with pytest.raises(ValueError):
        lib.plan(a, {"pessoa_01": "pessoa_07"})
    with pytest.raises(ValueError):
        lib.plan(a, {"pessoa_01": "Outros"})
