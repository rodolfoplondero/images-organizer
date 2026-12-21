"""Core logic: scan a folder, find faces, propose person groups, rename files, undo.

Photos are never copied or moved out of their folder. Each photo is renamed to
``<label>__<original name>``, where label is ``pessoa_NN`` (automatic group), a
name given by the user, ``sem_rosto`` (no face) or ``outros`` (only faces that
appear in a single photo).

State lives in ``<folder>/.images-organizer/``:
  state.json  photos keyed by content hash (original name, current name, faces)
              plus the rename history used by undo
  faces.npz   face embeddings, one array per photo hash
  thumbs/     cached face thumbnails for the window
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # HEIC support is optional
    pass

SEP = "__"
NO_FACE = "sem_rosto"
OTHERS = "outros"
AUTO_PREFIX = "pessoa_"
AUTO_RE = re.compile(r"^pessoa_\d+$", re.IGNORECASE)
STATE_DIR = ".images-organizer"
TMP_MARK = ".~tmp~"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
DEFAULT_THRESHOLD = 0.55
INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

ProgressFn = Callable[[int, int, str], None]


@dataclass
class Face:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in oriented image pixels
    score: float
    embedding: np.ndarray  # L2-normalized

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Photo:
    key: str  # sha1 of the file bytes
    original: str
    current: str
    size: int
    mtime: float
    faces: list[Face] | None = None  # None = not analyzed yet
    face: int | None = None  # index of the face that decided the group at the last apply

    @property
    def label(self) -> str | None:
        """Group label read from the current file name, or None when not prefixed."""
        suffix = SEP + self.original
        if self.current != self.original and self.current.endswith(suffix):
            label = self.current[: -len(suffix)]
            return label or None
        return None


@dataclass
class Assignment:
    label: str
    face: int | None  # face index that decided the label


@dataclass
class Group:
    label: str
    keys: list[str]
    rep: tuple[str, int] | None  # (photo key, face index) for the thumbnail

    @property
    def count(self) -> int:
        return len(self.keys)


@dataclass
class RenameItem:
    key: str
    src: str
    dst: str


@dataclass
class PlanResult:
    items: list[RenameItem] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


def is_auto(label: str | None) -> bool:
    return bool(label) and bool(AUTO_RE.match(label))


def is_named(label: str | None) -> bool:
    return bool(label) and not is_auto(label) and label.casefold() not in (NO_FACE, OTHERS)


def sanitize_name(name: str) -> str:
    """Make a user-typed group name safe for a Windows file name. Accents are kept."""
    name = INVALID_CHARS.sub("", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(". ")
    return name


def load_image(path: Path) -> Image.Image:
    """Open an image with its EXIF orientation applied, as RGB."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hide_on_windows(path: Path) -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x02)  # FILE_ATTRIBUTE_HIDDEN
        except Exception:
            pass


def _tmp_name(index: int, dst: str) -> str:
    return f"{TMP_MARK}{index}~{dst}"


class Library:
    """Photos of one folder plus their saved state."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.state_dir = self.folder / STATE_DIR
        self.state_path = self.state_dir / "state.json"
        self.emb_path = self.state_dir / "faces.npz"
        self.thumbs_dir = self.state_dir / "thumbs"
        self.photos: dict[str, Photo] = {}
        self.history: list[dict] = []
        # Manual corrections by the user, by photo hash:
        # links  = sets of photos that are the same person (never split by re-clustering)
        # cannot = photo -> photos it must never share a group with
        self.links: list[list[str]] = []
        self.cannot: dict[str, list[str]] = {}
        self.duplicates: list[str] = []  # file names skipped because their content repeats
        self._known: dict[str, Photo] = {}
        self._load()
        self._recover_pending()

    # ------------------------------------------------------------------ state

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        embeddings: dict[str, np.ndarray] = {}
        if self.emb_path.exists():
            with np.load(self.emb_path) as npz:
                embeddings = {k: npz[k] for k in npz.files}
        for key, p in data.get("photos", {}).items():
            faces = None
            if p.get("faces") is not None:
                emb = embeddings.get(key)
                faces = []
                for i, f in enumerate(p["faces"]):
                    if emb is None or i >= len(emb):
                        faces = None  # embeddings lost: analyze again
                        break
                    faces.append(Face(tuple(f["bbox"]), f["score"], emb[i]))
            self._known[key] = Photo(
                key=key,
                original=p["original"],
                current=p["current"],
                size=p.get("size", -1),
                mtime=p.get("mtime", -1.0),
                faces=faces,
                face=p.get("face"),
            )
        self.history = data.get("history", [])
        self.links = data.get("links", [])
        self.cannot = data.get("cannot", {})

    def save(self) -> None:
        self.state_dir.mkdir(exist_ok=True)
        _hide_on_windows(self.state_dir)
        everything = {**self._known, **self.photos}
        photos_json = {}
        embeddings = {}
        for key, p in everything.items():
            photos_json[key] = {
                "original": p.original,
                "current": p.current,
                "size": p.size,
                "mtime": p.mtime,
                "face": p.face,
                "faces": None
                if p.faces is None
                else [{"bbox": [float(v) for v in f.bbox], "score": float(f.score)} for f in p.faces],
            }
            if p.faces:
                embeddings[key] = np.stack([f.embedding for f in p.faces]).astype(np.float32)
        data = {
            "version": 1,
            "photos": photos_json,
            "history": self.history,
            "links": self.links,
            "cannot": self.cannot,
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)
        tmp_npz = self.state_dir / "faces.tmp.npz"
        np.savez(tmp_npz, **embeddings)
        os.replace(tmp_npz, self.emb_path)

    def _recover_pending(self) -> None:
        """Finish a rename (or undo) interrupted between its two phases.

        Temp files are named ``.~tmp~<i>~<final name>``; each one is moved to its
        final name. The next scan matches files by hash, so names left half-way
        are still recognized.
        """
        if self.folder.is_dir():
            for path in self.folder.iterdir():
                if not path.name.startswith(TMP_MARK):
                    continue
                final = path.name[len(TMP_MARK):].split("~", 1)[-1]
                target = self.folder / final
                if final and not target.exists():
                    os.rename(path, target)
        if self.history:
            status = self.history[-1].get("status")
            if status == "pending":
                self.history[-1]["status"] = "done"
            elif status == "undoing":
                self.history.pop()

    def recover(self) -> None:
        """Bring back files left with temp names by a failed rename, then save."""
        self._recover_pending()
        self.save()

    # ------------------------------------------------------------------- scan

    def image_files(self) -> list[Path]:
        if not self.folder.is_dir():
            return []
        return sorted(
            p
            for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith(TMP_MARK)
        )

    def scan(self, progress: ProgressFn | None = None) -> None:
        """Match the files on disk with the saved state, by content hash."""
        by_name = {p.current.casefold(): p for p in self._known.values()}
        files = self.image_files()
        found: dict[str, Photo] = {}
        self.duplicates = []
        for n, path in enumerate(files, 1):
            if progress:
                progress(n, len(files), f"Lendo {path.name}")
            stat = path.stat()
            cached = by_name.get(path.name.casefold())
            if cached and cached.size == stat.st_size and abs(cached.mtime - stat.st_mtime) < 1e-3:
                key = cached.key
            else:
                key = file_sha1(path)
            if key in found:
                self.duplicates.append(path.name)
                continue
            photo = self._known.get(key)
            if photo is None:
                photo = Photo(key, path.name, path.name, stat.st_size, stat.st_mtime)
                self._known[key] = photo
            photo.current = path.name
            photo.size = stat.st_size
            photo.mtime = stat.st_mtime
            found[key] = photo
        self.photos = found

    def pending_analysis(self) -> list[Photo]:
        return [p for p in self.photos.values() if p.faces is None]

    def analyze(
        self,
        detect: Callable[[Image.Image], list[Face]],
        progress: ProgressFn | None = None,
        should_stop: Callable[[], bool] | None = None,
        save_every: int = 10,
    ) -> int:
        """Find faces in photos not analyzed yet. Returns how many were analyzed."""
        todo = self.pending_analysis()
        done = 0
        for n, photo in enumerate(todo, 1):
            if should_stop and should_stop():
                break
            if progress:
                progress(n, len(todo), f"Analisando {photo.current}")
            try:
                img = load_image(self.folder / photo.current)
                photo.faces = detect(img)
            except Exception:
                photo.faces = []  # unreadable image: treat as no face
            done += 1
            if done % save_every == 0:
                self.save()
        self.save()
        return done

    # ---------------------------------------------------------------- groups

    def propose(self, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Assignment]:
        """Propose a label for every photo.

        Named groups are locked: their photos keep their label. Faces of the other
        photos first join a named group when close to its centroid, then the rest
        are clustered. Existing pessoa_NN numbers are kept for the clusters that
        overlap them most, so a re-cluster renames as few files as possible.
        """
        photos = [p for p in self.photos.values() if p.faces is not None]
        result: dict[str, Assignment] = {}

        # Locked named groups and their centroids.
        named_members: dict[str, list[np.ndarray]] = {}
        named_spelling: dict[str, str] = {}
        free: list[Photo] = []
        for p in photos:
            label = p.label
            if is_named(label):
                face = self._decisive_face(p)
                result[p.key] = Assignment(label, face)
                named_spelling.setdefault(label.casefold(), label)
                if face is not None:
                    named_members.setdefault(label, []).append(p.faces[face].embedding)
            else:
                free.append(p)
        named_labels = list(named_members)
        centroids = (
            _normalize(np.stack([np.mean(named_members[l], axis=0) for l in named_labels]))
            if named_labels
            else np.zeros((0, 1))
        )

        # Faces of free photos: join a named group or go to clustering.
        face_label: dict[tuple[str, int], str] = {}
        to_cluster: list[tuple[str, int]] = []
        for p in free:
            for i, f in enumerate(p.faces or []):
                if len(named_labels):
                    dist = 1.0 - centroids @ f.embedding
                    best = int(np.argmin(dist))
                    if dist[best] < threshold:
                        face_label[(p.key, i)] = named_labels[best]
                        continue
                to_cluster.append((p.key, i))

        cluster_of: dict[tuple[str, int], int] = {}
        if to_cluster:
            emb = np.stack([self.photos[k].faces[i].embedding for k, i in to_cluster])
            ids = _cluster(emb, threshold)
            cluster_of = dict(zip(to_cluster, ids))

        # A cluster is a real group only when its faces come from 2+ photos.
        cluster_photos: dict[int, set[str]] = {}
        for (k, _), c in cluster_of.items():
            cluster_photos.setdefault(c, set()).add(k)
        real = {c for c, ks in cluster_photos.items() if len(ks) >= 2}

        # Each free photo goes to the group of its largest face that is in a group.
        chosen_cluster: dict[str, tuple[int, int]] = {}
        for p in free:
            if not p.faces:
                result[p.key] = Assignment(NO_FACE, None)
                continue
            order = sorted(range(len(p.faces)), key=lambda i: p.faces[i].area, reverse=True)
            for i in order:
                if (p.key, i) in face_label:
                    result[p.key] = Assignment(face_label[(p.key, i)], i)
                    break
                c = cluster_of.get((p.key, i))
                if c is not None and c in real:
                    chosen_cluster[p.key] = (c, i)
                    break
            else:
                result[p.key] = Assignment(OTHERS, None)

        # Number clusters, reusing existing pessoa_NN labels by overlap.
        members: dict[int, list[str]] = {}
        for k, (c, _) in chosen_cluster.items():
            members.setdefault(c, []).append(k)
        overlap: list[tuple[int, int, str]] = []
        for c, ks in members.items():
            counts: dict[str, int] = {}
            for k in ks:
                old = self.photos[k].label
                if is_auto(old):
                    counts[old.lower()] = counts.get(old.lower(), 0) + 1
            overlap.extend((n, c, old) for old, n in counts.items())
        overlap.sort(key=lambda t: (-t[0], t[2]))
        cluster_label: dict[int, str] = {}
        used: set[str] = set()
        for _, c, old in overlap:
            if c not in cluster_label and old not in used:
                cluster_label[c] = old
                used.add(old)
        taken = {int(l.split("_")[1]) for l in used}
        existing_auto = {
            int(p.label.split("_")[1]) for p in self.photos.values() if is_auto(p.label)
        }
        next_no = max(existing_auto | taken, default=0) + 1
        for c in sorted(members, key=lambda c: (-len(members[c]), min(members[c]))):
            if c not in cluster_label:
                cluster_label[c] = f"{AUTO_PREFIX}{next_no:02d}"
                next_no += 1
        for k, (c, i) in chosen_cluster.items():
            result[k] = Assignment(cluster_label[c], i)
        return self._apply_constraints(result, threshold, next_no)

    # ------------------------------------------------------- manual corrections

    def _apply_constraints(
        self, result: dict[str, Assignment], threshold: float, next_no: int
    ) -> dict[str, Assignment]:
        """Apply the user's corrections on top of the automatic proposal."""
        # Same person: every linked photo gets one label. Names win over numbers.
        for comp in self.links:
            members = [k for k in comp if k in result]
            if len(members) < 2:
                continue
            votes: dict[str, int] = {}
            for k in members:
                # A photo taken out of a group does not vote for that group's label.
                forbidden = {result[o].label for o in self.cannot.get(k, []) if o in result}
                if result[k].label in forbidden:
                    continue
                votes[result[k].label] = votes.get(result[k].label, 0) + 1
            named = [l for l in votes if is_named(l)]
            auto = [l for l in votes if is_auto(l)]
            pool = named or auto
            if pool:
                label = sorted(pool, key=lambda l: (-votes[l], l.casefold()))[0]
            else:  # only sem_rosto / outros photos: a new group
                label = f"{AUTO_PREFIX}{next_no:02d}"
                next_no += 1
            centroid = self._centroid(result, [k for k in members if result[k].label == label])
            for k in members:
                result[k] = Assignment(label, self._best_face(k, centroid))

        # Not this person: move the photo out of a group it was taken out of.
        # A link is newer than any separation of the same photo (separating drops
        # its links), so linked photos skip this step.
        linked = {k for comp in self.links for k in comp}
        for key, others in self.cannot.items():
            if key not in result or key in linked:
                continue
            bad = {result[o].label for o in others if o in result} - {NO_FACE, OTHERS}
            if result[key].label not in bad:
                continue
            photo = self.photos[key]
            if not photo.faces:
                result[key] = Assignment(NO_FACE, None)
                continue
            groups: dict[str, list[str]] = {}
            for k, a in result.items():
                if a.label not in bad and a.label not in (NO_FACE, OTHERS) and k != key:
                    groups.setdefault(a.label, []).append(k)
            best: tuple[float, str, int] | None = None
            for label, keys in groups.items():
                centroid = self._centroid(result, keys)
                if centroid is None:
                    continue
                for i, f in enumerate(photo.faces):
                    dist = 1.0 - float(centroid @ f.embedding)
                    if dist < threshold and (best is None or dist < best[0]):
                        best = (dist, label, i)
            result[key] = Assignment(best[1], best[2]) if best else Assignment(OTHERS, None)
        return result

    def _centroid(self, result: dict[str, Assignment], keys: list[str]) -> np.ndarray | None:
        embs = [
            self.photos[k].faces[result[k].face].embedding
            for k in keys
            if result[k].face is not None and self.photos[k].faces
        ]
        if not embs:
            return None
        return _normalize(np.mean(embs, axis=0, keepdims=True))[0]

    def _best_face(self, key: str, centroid: np.ndarray | None) -> int | None:
        photo = self.photos[key]
        if not photo.faces:
            return None
        if centroid is None:
            return max(range(len(photo.faces)), key=lambda i: photo.faces[i].area)
        return max(range(len(photo.faces)), key=lambda i: float(centroid @ photo.faces[i].embedding))

    def _snapshot_constraints(self) -> None:
        self.history.append(
            {
                "type": "constraints",
                "status": "done",
                "links": [list(c) for c in self.links],
                "cannot": {k: list(v) for k, v in self.cannot.items()},
            }
        )

    def link(self, keys: list[str]) -> None:
        """Mark photos as the same person (merge groups). One undo step."""
        if len(set(keys)) < 2:
            return
        self._snapshot_constraints()
        self._link(keys)
        self.save()

    def separate(self, keys: list[str], group_keys: list[str]) -> None:
        """Take photos out of a group: they never go back with the rest of it. One undo step."""
        self._snapshot_constraints()
        self._separate(keys, group_keys)
        self.save()

    def move(self, keys: list[str], group_keys: list[str], target_keys: list[str]) -> None:
        """Move photos from their group to another group. One undo step."""
        self._snapshot_constraints()
        self._separate(keys, group_keys)
        self._link(list(keys) + list(target_keys))
        self.save()

    def _link(self, keys: list[str]) -> None:
        merged = set(keys)
        rest = []
        for comp in self.links:
            if merged & set(comp):
                merged |= set(comp)
            else:
                rest.append(comp)
        self.links = rest + [sorted(merged)]
        for k in merged:  # a new "same person" overrides an old "not this person"
            if k in self.cannot:
                left = [o for o in self.cannot[k] if o not in merged]
                if left:
                    self.cannot[k] = left
                else:
                    del self.cannot[k]

    def _separate(self, keys: list[str], group_keys: list[str]) -> None:
        moving = set(keys)
        rest = set(group_keys) - moving
        self.links = [
            [k for k in comp if k not in moving] for comp in self.links
        ]
        self.links = [c for c in self.links if len(c) >= 2]
        for k in moving:
            self.cannot[k] = sorted(set(self.cannot.get(k, [])) | rest)

    def _decisive_face(self, photo: Photo) -> int | None:
        if not photo.faces:
            return None
        if photo.face is not None and 0 <= photo.face < len(photo.faces):
            return photo.face
        return max(range(len(photo.faces)), key=lambda i: photo.faces[i].area)

    def current_assignment(self) -> dict[str, Assignment]:
        """Labels as they are on disk now (unprefixed photos get no entry)."""
        out = {}
        for p in self.photos.values():
            if p.label:
                out[p.key] = Assignment(p.label, self._decisive_face(p))
        return out

    def groups(self, assignment: dict[str, Assignment]) -> list[Group]:
        by_label: dict[str, list[str]] = {}
        for k, a in assignment.items():
            by_label.setdefault(a.label, []).append(k)
        groups = []
        for label, keys in by_label.items():
            rep = None
            best = -1.0
            for k in keys:
                a = assignment[k]
                if a.face is None:
                    continue
                f = self.photos[k].faces[a.face]
                quality = f.score * f.area
                if quality > best:
                    best, rep = quality, (k, a.face)
            groups.append(Group(label, sorted(keys, key=lambda k: self.photos[k].original), rep))

        def order(g: Group):
            special = g.label in (NO_FACE, OTHERS)
            return (special, g.label == OTHERS, -g.count, g.label.casefold())

        return sorted(groups, key=order)

    # ---------------------------------------------------------------- rename

    def plan(self, assignment: dict[str, Assignment], names: dict[str, str] | None = None) -> PlanResult:
        """Rename plan for an assignment. ``names`` maps a group label to a new name."""
        names = names or {}
        spelling = {
            p.label.casefold(): p.label for p in self.photos.values() if is_named(p.label)
        }
        result = PlanResult()
        targets: dict[str, RenameItem | None] = {}
        planned: list[tuple[Photo, str]] = []
        for key, a in assignment.items():
            photo = self.photos[key]
            label = a.label
            new = sanitize_name(names.get(label, "")) if names.get(label) else ""
            if new:
                if is_auto(new) or new.casefold() in (NO_FACE, OTHERS):
                    raise ValueError(f"Nome reservado: {new}")
                label = spelling.get(new.casefold(), new)
                spelling.setdefault(new.casefold(), label)
            planned.append((photo, f"{label}{SEP}{photo.original}"))

        moving = {photo.current.casefold() for photo, dst in planned if dst != photo.current}
        on_disk = {p.name.casefold() for p in self.folder.iterdir()} if self.folder.is_dir() else set()
        for photo, dst in planned:
            if dst == photo.current:
                targets[dst.casefold()] = None
        for photo, dst in planned:
            if dst == photo.current:
                continue
            fold = dst.casefold()
            same_file = fold == photo.current.casefold()
            blocked = fold in targets or (fold in on_disk and fold not in moving and not same_file)
            if blocked:
                result.conflicts.append(photo.current)
                continue
            item = RenameItem(photo.key, photo.current, dst)
            targets[fold] = item
            result.items.append(item)
        return result

    def apply(self, plan: PlanResult, assignment: dict[str, Assignment] | None = None) -> int:
        """Rename files in two phases, journaled so an interruption can be finished."""
        items = plan.items
        if not items:
            return 0
        batch = {"status": "pending", "renames": [[it.src, it.dst] for it in items]}
        self.history.append(batch)
        self.save()
        self._rename_two_phase([(it.src, it.dst) for it in items])
        for it in items:
            photo = self.photos[it.key]
            photo.current = it.dst
            if assignment and it.key in assignment:
                photo.face = assignment[it.key].face
        batch["status"] = "done"
        self.save()
        return len(items)

    def _rename_two_phase(self, pairs: list[tuple[str, str]]) -> None:
        for i, (src, dst) in enumerate(pairs):
            os.rename(self.folder / src, self.folder / _tmp_name(i, dst))
        for i, (_, dst) in enumerate(pairs):
            os.rename(self.folder / _tmp_name(i, dst), self.folder / dst)

    def can_undo(self) -> bool:
        return any(b.get("status") == "done" for b in self.history)

    def _ensure_scanned(self) -> None:
        if not self.photos and self.image_files():
            self.scan()

    def undo(self) -> int:
        """Reverse the last rename batch."""
        self._ensure_scanned()
        while self.history and self.history[-1].get("status") != "done":
            self.history.pop()
        if not self.history:
            return 0
        batch = self.history[-1]
        if batch.get("type") == "constraints":
            self.links = batch["links"]
            self.cannot = batch["cannot"]
            self.history.pop()
            self.save()
            return 1
        by_name = {p.current: p for p in self.photos.values()}
        pairs = [(dst, src) for src, dst in batch["renames"] if dst in by_name]
        if batch["renames"] and not pairs:
            return 0  # files were renamed elsewhere; keep the step rather than lose it
        batch["status"] = "undoing"
        self.save()
        self._rename_two_phase(pairs)
        for cur, prev in pairs:
            by_name[cur].current = prev
        self.history.pop()
        self.save()
        return len(pairs)

    def restore_plan(self) -> PlanResult:
        """Plan that gives every photo its original name back."""
        self._ensure_scanned()
        result = PlanResult()
        on_disk = {p.name.casefold() for p in self.folder.iterdir()}
        moving = {p.current.casefold() for p in self.photos.values() if p.current != p.original}
        seen: set[str] = set()
        for p in self.photos.values():
            if p.current == p.original:
                seen.add(p.original.casefold())
                continue
            fold = p.original.casefold()
            if fold in seen or (fold in on_disk and fold not in moving and fold != p.current.casefold()):
                result.conflicts.append(p.current)
                continue
            seen.add(fold)
            result.items.append(RenameItem(p.key, p.current, p.original))
        return result

    # ----------------------------------------------------------------- thumbs

    def face_thumbnail(self, key: str, face: int | None, size: int = 112) -> Image.Image:
        photo = self.photos[key]
        cache = self.thumbs_dir / f"{key}_{face if face is not None else 'p'}_{size}.jpg"
        if cache.exists():
            with Image.open(cache) as img:
                return img.copy()
        img = load_image(self.folder / photo.current)
        if face is not None and photo.faces:
            x1, y1, x2, y2 = photo.faces[face].bbox
            w, h = x2 - x1, y2 - y1
            pad = 0.35 * max(w, h)
            box = (
                max(0, int(x1 - pad)),
                max(0, int(y1 - pad)),
                min(img.width, int(x2 + pad)),
                min(img.height, int(y2 + pad)),
            )
            img = img.crop(box)
        img = ImageOps.fit(img, (size, size)) if face is not None else _contain(img, size)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        img.save(cache, "JPEG", quality=85)
        return img

    def photo_thumbnail(self, key: str, face: int | None, size: int = 180) -> Image.Image:
        """Whole photo, shrunk to fit ``size``, with a box around the face that decided its group."""
        photo = self.photos[key]
        cache = self.thumbs_dir / f"{key}_photo{face if face is not None else ''}_{size}.jpg"
        if cache.exists():
            with Image.open(cache) as img:
                return img.copy()
        img = _contain(load_image(self.folder / photo.current), size)
        if face is not None and photo.faces:
            full = load_image_size(self.folder / photo.current)
            scale = img.width / full[0]
            x1, y1, x2, y2 = (v * scale for v in photo.faces[face].bbox)
            width = max(2, size // 60)
            ImageDraw.Draw(img).rectangle((x1, y1, x2, y2), outline=(26, 115, 232), width=width)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        img.save(cache, "JPEG", quality=85)
        return img


def load_image_size(path: Path) -> tuple[int, int]:
    """Size of an image after its EXIF orientation is applied, without decoding it."""
    with Image.open(path) as img:
        w, h = img.size
        orientation = img.getexif().get(0x0112, 1)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def _contain(img: Image.Image, size: int) -> Image.Image:
    img = img.copy()
    img.thumbnail((size, size))
    return img


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def _cluster(emb: np.ndarray, threshold: float) -> list[int]:
    if len(emb) == 1:
        return [0]
    from sklearn.cluster import AgglomerativeClustering

    model = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=threshold
    )
    return [int(x) for x in model.fit_predict(emb)]


class InsightFaceDetector:
    """Face detector + embedder backed by InsightFace (buffalo_l, CPU)."""

    def __init__(self, max_side: int = 1600, min_score: float = 0.6, min_face: int = 40):
        self.max_side = max_side
        self.min_score = min_score
        self.min_face = min_face
        self._app = None

    def load(self) -> None:
        if self._app is not None:
            return
        import warnings

        warnings.filterwarnings("ignore", category=FutureWarning)  # noisy scikit-image notice
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(640, 640))
        self._app = app

    def __call__(self, img: Image.Image) -> list[Face]:
        self.load()
        scale = min(1.0, self.max_side / max(img.width, img.height))
        if scale < 1.0:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        bgr = np.asarray(img)[:, :, ::-1].copy()
        faces = []
        for f in self._app.get(bgr):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            if f.det_score < self.min_score or min(x2 - x1, y2 - y1) < self.min_face:
                continue
            emb = np.asarray(f.normed_embedding, dtype=np.float32)
            faces.append(Face((x1 / scale, y1 / scale, x2 / scale, y2 / scale), float(f.det_score), emb))
        return faces
