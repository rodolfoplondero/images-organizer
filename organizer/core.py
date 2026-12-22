"""Core logic: scan a folder, find faces, suggest an order, rename in sequence.

Photos are never copied or moved out of their folder. Each photo is renamed to
``<sequence>__<original name>`` (``0001__IMG_1234.jpg``), so sorting the folder
by name shows the photos in the suggested order.

The order is a chain: each photo is followed by the most similar one, so takes
of the same pose sit next to each other and similar pictures follow. Similarity
mixes three things:
  people  who is in the photo (face clusters; background faces and people seen
          in a single photo do not count)
  pose    where each person's face is in the frame, and how big
  image   a tiny colour thumbnail of the whole picture
Photos with only unknown faces come after the chain, then photos with no face.

The user can drag photos to another place; that order is saved, the slider
never reshuffles it, and new photos are put next to their most similar photo.

State lives in ``<folder>/.images-organizer/``:
  state.json  photos keyed by content hash (original name, current name, faces,
              size, EXIF date), the manual order and the history used by undo
  faces.npz   face embeddings, one array per photo hash
  looks.npz   tiny image descriptors, one per photo hash
  thumbs/     cached thumbnails for the window
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import piexif
from PIL import Image, ImageDraw, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # HEIC support is optional
    pass

SEP = "__"
STATE_DIR = ".images-organizer"
TMP_MARK = ".~tmp~"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}
DEFAULT_THRESHOLD = 0.55
BACKGROUND_RATIO = 1 / 3  # a face smaller than this fraction of the largest face is background
LOOK_SIDE = 16  # image descriptor = LOOK_SIDE x LOOK_SIDE colour thumbnail
W_PEOPLE, W_POSE, W_IMAGE = 12.0, 1.0, 1.0  # people dominate: other people = far away
# A photo with no recognized person (face turned away, looking down) joins the
# recognized photo it looks almost the same as; above this it goes to the end.
ATTACH_IMAGE = 0.12
SAME_PICTURE = 0.05  # image distance below which two photos are takes of one picture
# Date tags written so photo services (Google Fotos) show the chosen order.
DATE_TAGS = (
    ("0th", piexif.ImageIFD.DateTime),
    ("Exif", piexif.ExifIFD.DateTimeOriginal),
    ("Exif", piexif.ExifIFD.DateTimeDigitized),
)
DATE_STEP = timedelta(seconds=1)
NAME_DATE = re.compile(r"(?:IMG|VID|PXL|IMG_)[-_]?(\d{8})[-_]")  # e.g. IMG-20260726-WA0001.jpg

ProgressFn = Callable[[int, int, str], None]


@dataclass
class Face:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in oriented image pixels
    score: float
    embedding: np.ndarray  # L2-normalized

    @property
    def side(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(np.sqrt(max(0.0, x2 - x1) * max(0.0, y2 - y1)))

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Photo:
    key: str  # sha1 of the file bytes
    original: str
    current: str
    size: int
    mtime: float
    faces: list[Face] | None = None  # None = not analyzed yet
    taken: str | None = None  # EXIF date "YYYY:MM:DD HH:MM:SS", "" = none, None = not read
    dims: tuple[int, int] | None = None  # oriented width, height
    look: np.ndarray | None = None  # image descriptor

    def main_faces(self) -> list[int]:
        """Indexes of the faces that are not background."""
        if not self.faces:
            return []
        biggest = max(f.side for f in self.faces)
        return [i for i, f in enumerate(self.faces) if f.side >= BACKGROUND_RATIO * biggest]


@dataclass
class Proposal:
    keys: list[str]  # photos in order
    marks: dict[str, list[tuple[int, int]]]  # photo -> [(face index, person number)]
    manual: bool = False  # True when the order comes from the user's drags

    def sequence(self) -> dict[str, str]:
        """Photo -> sequence prefix ("0001", ...)."""
        width = max(4, len(str(len(self.keys))))
        return {k: f"{n:0{width}d}" for n, k in enumerate(self.keys, 1)}

    def people(self, key: str) -> list[int]:
        return sorted({n for _, n in self.marks.get(key, [])})

    def by_person(self) -> dict[int, list[str]]:
        """Person number -> photos with that person, in the order of the list."""
        out: dict[int, list[str]] = {}
        for k in self.keys:
            for n in self.people(k):
                out.setdefault(n, []).append(k)
        return dict(sorted(out.items()))


@dataclass
class RenameItem:
    key: str
    src: str
    dst: str


@dataclass
class PlanResult:
    items: list[RenameItem] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


def load_image(path: Path) -> Image.Image:
    """Open an image with its EXIF orientation applied, as RGB."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def load_image_size(path: Path) -> tuple[int, int]:
    """Size of an image after its EXIF orientation is applied, without decoding it."""
    with Image.open(path) as img:
        w, h = img.size
        orientation = img.getexif().get(0x0112, 1)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def read_taken(path: Path) -> str:
    """EXIF date the photo was taken, or "" when there is none."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            value = exif.get_ifd(0x8769).get(36867) or exif.get(306) or ""
    except Exception:
        return ""
    return str(value).strip("\x00 ")


def parse_taken(value: str | None) -> datetime | None:
    try:
        return datetime.strptime(value[:19], "%Y:%m:%d %H:%M:%S") if value else None
    except ValueError:
        return None


def name_date(name: str) -> datetime | None:
    """Day in a name such as ``IMG-20260726-WA0001.jpg`` (WhatsApp, phones)."""
    m = NAME_DATE.search(name)
    try:
        return datetime.strptime(m.group(1), "%Y%m%d") if m else None
    except ValueError:
        return None


def _is_jpeg(path: Path) -> bool:
    return path.suffix.lower() in (".jpg", ".jpeg")


def read_dates(path: Path) -> dict[str, str | None]:
    """The date tags of a JPEG as text (None when missing), keyed by tag number."""
    exif = piexif.load(path.read_bytes())
    out: dict[str, str | None] = {}
    for ifd, tag in DATE_TAGS:
        value = exif[ifd].get(tag)
        out[str(tag)] = value.decode("ascii", "replace").strip("\x00 ") if value else None
    return out


def write_dates(path: Path, values: dict[str, str | None]) -> str:
    """Set the date tags of a JPEG without touching the image data or other tags.

    Only the EXIF block is rewritten (lossless); a missing value removes the tag.
    The new file is written next to the old one and swapped in, so a failure
    never leaves a broken photo. Returns the content hash of the new file.
    """
    raw = path.read_bytes()
    exif = piexif.load(raw)
    for ifd, tag in DATE_TAGS:
        value = values.get(str(tag))
        if value is None:
            exif[ifd].pop(tag, None)
        else:
            exif[ifd][tag] = value.encode("ascii")
    out = io.BytesIO()
    piexif.insert(piexif.dump(exif), raw, out)
    data = out.getvalue()
    tmp = path.with_name(f".{path.name}.dates.part")
    tmp.write_bytes(data)
    try:
        with Image.open(tmp) as img:
            img.verify()
        _replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()


def image_look(img: Image.Image) -> np.ndarray:
    """Tiny colour descriptor of a whole picture: zero mean, unit length."""
    v = np.asarray(img.convert("RGB").resize((LOOK_SIDE, LOOK_SIDE), Image.BILINEAR), dtype=np.float32).ravel()
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def file_sha1(path: Path) -> str:
    h = hashlib.sha1(usedforsecurity=False)  # file identity, not security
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


def _replace(src: Path, dst: Path, tries: int = 20) -> None:
    """os.replace that waits out a brief lock (antivirus or indexer reading the new file)."""
    for attempt in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.05)


def _tmp_name(index: int, dst: str) -> str:
    return f"{TMP_MARK}{index}~{dst}"


class Library:
    """Photos of one folder plus their saved state."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.state_dir = self.folder / STATE_DIR
        self.state_path = self.state_dir / "state.json"
        self.emb_path = self.state_dir / "faces.npz"
        self.look_path = self.state_dir / "looks.npz"
        self.thumbs_dir = self.state_dir / "thumbs"
        self.photos: dict[str, Photo] = {}
        self.history: list[dict] = []
        self.order: list[str] | None = None  # manual order set by dragging, by photo hash
        self.duplicates: list[str] = []  # file names skipped because their content repeats
        self.aliases: dict[str, str] = {}  # hash after a date write -> the photo's key
        self.dates_written = (0, 0)  # last apply: (EXIF dates, file dates only)
        self._known: dict[str, Photo] = {}
        self._load()
        self._recover_pending()

    # ------------------------------------------------------------------ state

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        embeddings: dict[str, np.ndarray] = {}
        looks: dict[str, np.ndarray] = {}
        if self.emb_path.exists():
            with np.load(self.emb_path) as npz:
                embeddings = {k: npz[k] for k in npz.files}
        if self.look_path.exists():
            with np.load(self.look_path) as npz:
                looks = {k: npz[k] for k in npz.files}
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
                taken=p.get("taken"),
                dims=tuple(p["dims"]) if p.get("dims") else None,
                look=looks.get(key),
            )
        self.history = data.get("history", [])
        self.order = data.get("order")
        self.aliases = data.get("aliases", {})
        if data.get("version", 1) < 3:
            # Older corrections grouped people or scenes; they mean nothing for a chain.
            self.history = [b for b in self.history if b.get("type") != "constraints"]

    def save(self) -> None:
        self.state_dir.mkdir(exist_ok=True)
        _hide_on_windows(self.state_dir)
        everything = {**self._known, **self.photos}
        photos_json = {}
        embeddings = {}
        looks = {}
        for key, p in everything.items():
            photos_json[key] = {
                "original": p.original,
                "current": p.current,
                "size": p.size,
                "mtime": p.mtime,
                "taken": p.taken,
                "dims": list(p.dims) if p.dims else None,
                "faces": None
                if p.faces is None
                else [{"bbox": [float(v) for v in f.bbox], "score": float(f.score)} for f in p.faces],
            }
            if p.faces:
                embeddings[key] = np.stack([f.embedding for f in p.faces]).astype(np.float32)
            if p.look is not None:
                looks[key] = p.look.astype(np.float32)
        data = {
            "version": 3,
            "photos": photos_json,
            "order": self.order,
            "history": self.history,
            "aliases": self.aliases,
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        _replace(tmp, self.state_path)
        for path, arrays in ((self.emb_path, embeddings), (self.look_path, looks)):
            tmp_npz = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp_npz, **arrays)
            _replace(tmp_npz, path)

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
                final = path.name[len(TMP_MARK) :].split("~", 1)[-1]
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
                key = self.aliases.get(key, key)  # same photo, dates written by us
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

    def _ensure_scanned(self) -> None:
        if not self.photos and self.image_files():
            self.scan()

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
            path = self.folder / photo.current
            try:
                img = load_image(path)
                photo.faces = detect(img)
                photo.dims = img.size
                photo.look = image_look(img)
            except Exception:
                photo.faces = []  # unreadable image: treat as no face
            photo.taken = read_taken(path)
            done += 1
            if done % save_every == 0:
                self.save()
        # Photos analyzed by an older version miss the newer details.
        old = [p for p in self.photos.values() if p.faces is not None and (p.look is None or p.taken is None)]
        for n, photo in enumerate(old, 1):
            if should_stop and should_stop():
                break
            if progress:
                progress(n, len(old), f"Completando {photo.current}")
            path = self.folder / photo.current
            try:
                img = load_image(path)
                photo.dims = img.size
                photo.look = image_look(img)
            except Exception:
                photo.look = np.zeros(LOOK_SIDE * LOOK_SIDE * 3, dtype=np.float32)
            photo.taken = read_taken(path)
        self.save()
        return done

    # ------------------------------------------------------------------ order

    def propose(self, threshold: float = DEFAULT_THRESHOLD) -> Proposal:
        """Suggested order of the analyzed photos (or the user's saved order)."""
        photos = sorted(
            (p for p in self.photos.values() if p.faces is not None),
            key=lambda p: (p.original.casefold(), p.key),
        )
        marks = self._people(photos, threshold)
        if not photos:
            return Proposal([], marks)
        dist = self._distances(photos, marks)
        index = {p.key: i for i, p in enumerate(photos)}

        if self.order is not None:
            keys = [k for k in self.order if k in index]
            for p in photos:  # new photos go right after their most similar photo
                if p.key in keys:
                    continue
                if keys:
                    near = min(keys, key=lambda k: (dist[index[p.key], index[k]], keys.index(k)))
                    keys.insert(keys.index(near) + 1, p.key)
                else:
                    keys.append(p.key)
            return Proposal(keys, marks, manual=True)

        with_people = [i for i, p in enumerate(photos) if marks[p.key]]
        image = _image_distance(photos)
        attached: dict[int, list[int]] = {}  # recognized photo -> look-alikes without people
        rest = []
        for i, p in enumerate(photos):
            if marks[p.key]:
                continue
            near = min(with_people, key=lambda j: image[i, j], default=None)
            if near is not None and image[i, near] < ATTACH_IMAGE:
                attached.setdefault(near, []).append(i)
            else:
                rest.append(i)
        chain = []
        for j in _chain(with_people, dist):
            chain.append(j)
            chain += sorted(attached.get(j, []), key=lambda i: image[i, j])
        unknown = [i for i in rest if photos[i].faces]
        no_face = [i for i in rest if not photos[i].faces]
        keys = [photos[i].key for i in chain]
        for part in (unknown, no_face):
            keys += [photos[i].key for i in _chain(part, dist)]
        return Proposal(keys, marks)

    def _people(self, photos: list[Photo], threshold: float) -> dict[str, list[tuple[int, int]]]:
        """Cluster foreground faces into people seen in 2+ photos, numbered by frequency."""
        faces = [(p.key, i) for p in photos for i in p.main_faces()]
        cluster_of: dict[tuple[str, int], int] = {}
        if faces:
            # The tree depends only on the faces; the slider just cuts it elsewhere.
            if getattr(self, "_tree_for", None) != faces:
                emb = np.stack([self.photos[k].faces[i].embedding for k, i in faces])
                self._tree, self._tree_for = _face_tree(emb), list(faces)
            cluster_of = dict(zip(faces, _cluster(self._tree, len(faces), threshold), strict=True))
        photos_of: dict[int, set[str]] = {}
        for (k, _), c in cluster_of.items():
            photos_of.setdefault(c, set()).add(k)
        real = [c for c, ks in photos_of.items() if len(ks) >= 2]
        real.sort(key=lambda c: (-len(photos_of[c]), min(self.photos[k].original for k in photos_of[c])))
        person = {c: n for n, c in enumerate(real, 1)}
        return {
            p.key: sorted(
                (i, person[cluster_of[(p.key, i)]]) for i in p.main_faces() if cluster_of.get((p.key, i)) in person
            )
            for p in photos
        }

    def _distances(self, photos: list[Photo], marks: dict[str, list[tuple[int, int]]]) -> np.ndarray:
        """Pairwise distance mixing people, pose (face places) and the whole image."""
        n = len(photos)
        people_n = max([num for m in marks.values() for _, num in m], default=0)
        member = np.zeros((n, people_n + 1), dtype=np.float32)
        for a, p in enumerate(photos):
            for _, num in marks[p.key]:
                member[a, num] = 1.0
        inter = member @ member.T
        sizes = member.sum(axis=1)
        union = sizes[:, None] + sizes[None, :] - inter
        people = np.where(union > 0, 1.0 - inter / np.maximum(union, 1), 0.0)
        has_face = np.array([bool(p.faces) for p in photos])
        people[has_face[:, None] != has_face[None, :]] = 1.0  # face vs no face

        image = _image_distance(photos)

        # Pose: for people in both photos, how far their faces moved and resized.
        spot = np.zeros((n, people_n + 1, 3), dtype=np.float32)  # x, y (0..1) and size per person
        unknown = np.zeros(n, dtype=np.float32)
        for a, p in enumerate(photos):
            w, h = p.dims or (1, 1)
            scale = float(max(w, h)) or 1.0
            for i, num in marks[p.key]:
                cx, cy = p.faces[i].center
                spot[a, num] = (cx / w, cy / h, p.faces[i].side / scale)
            unknown[a] = len(p.main_faces()) - len(marks[p.key])
        total = np.zeros((n, n), dtype=np.float32)
        for q in range(1, people_n + 1):
            on = member[:, q] > 0
            if on.sum() < 2:
                continue
            idx = np.flatnonzero(on)
            sq = spot[idx, q]
            moved = np.hypot(sq[:, None, 0] - sq[None, :, 0], sq[:, None, 1] - sq[None, :, 1])
            resized = np.abs(sq[:, None, 2] - sq[None, :, 2])
            total[np.ix_(idx, idx)] += np.minimum(1.0, 2.0 * moved + 2.0 * resized)
        unmatched = sizes[:, None] + sizes[None, :] - 2 * inter + np.abs(unknown[:, None] - unknown[None, :])
        count = inter + unmatched
        pose = np.where(count > 0, (total + unmatched) / np.maximum(count, 1), 0.0)
        pose[(inter == 0) & ((sizes[:, None] + sizes[None, :]) > 0)] = 1.0  # no one in common
        np.fill_diagonal(pose, 0.0)
        dist = W_PEOPLE * people + W_POSE * pose + W_IMAGE * image
        # Near-copies of one picture (a face found in one take, missed in the next)
        # stay together whatever the face detector said.
        same = image < SAME_PICTURE
        dist[same] = np.minimum(dist[same], W_IMAGE * image[same])
        return dist

    # ------------------------------------------------------------ manual order

    def set_order(self, keys: list[str]) -> None:
        """Save the order the user arranged. One undo step."""
        self.history.append({"type": "order", "status": "done", "order": self.order})
        self.order = list(keys)
        self.save()

    def reset_order(self) -> None:
        """Forget the user's order and go back to the suggestion. One undo step."""
        if self.order is None:
            return
        self.history.append({"type": "order", "status": "done", "order": self.order})
        self.order = None
        self.save()

    # ---------------------------------------------------------------- rename

    def plan(self, prefixes: dict[str, str]) -> PlanResult:
        """Rename plan: photo -> ``<prefix>__<original name>``."""
        result = PlanResult()
        planned = [(self.photos[k], f"{pre}{SEP}{self.photos[k].original}") for k, pre in prefixes.items()]
        moving = {photo.current.casefold() for photo, dst in planned if dst != photo.current}
        on_disk = {p.name.casefold() for p in self.folder.iterdir()} if self.folder.is_dir() else set()
        targets: set[str] = {dst.casefold() for photo, dst in planned if dst == photo.current}
        for photo, dst in planned:
            if dst == photo.current:
                continue
            fold = dst.casefold()
            same_file = fold == photo.current.casefold()
            if fold in targets or (fold in on_disk and fold not in moving and not same_file):
                result.conflicts.append(photo.current)
                continue
            targets.add(fold)
            result.items.append(RenameItem(photo.key, photo.current, dst))
        return result

    def first_date(self) -> datetime | None:
        """Earliest date among the photos: EXIF date taken, else the day in the name."""
        found = [parse_taken(p.taken) or name_date(p.original) for p in self.photos.values()]
        found = [d for d in found if d]
        return min(found) if found else None

    def apply(
        self,
        plan: PlanResult,
        order: list[str] | None = None,
        start: datetime | None = None,
        progress: ProgressFn | None = None,
    ) -> int:
        """Rename files in two phases, journaled so an interruption can be finished.

        ``order`` (the order the names follow) is kept, so later changes such as
        the slider or new photos do not reshuffle what is already on disk.
        With ``start``, each photo in ``order`` also gets a date taken one second
        after the previous one, so photo services show the same order. The old
        dates are kept in the same step, so one undo brings back both.
        """
        items = plan.items
        dated = [k for k in (order or []) if k in self.photos] if start else []
        if not items and not dated:
            return 0
        batch = {"status": "pending", "renames": [[it.src, it.dst] for it in items]}
        if order is not None:
            batch["order"] = self.order
            self.order = list(order)
        if dated:
            batch["dates"] = [self._old_dates(k) for k in dated]
        self.history.append(batch)
        self.save()
        self._rename_two_phase([(it.src, it.dst) for it in items])
        for it in items:
            self.photos[it.key].current = it.dst
        if dated:
            stamps = [(start + n * DATE_STEP).strftime("%Y:%m:%d %H:%M:%S") for n in range(len(dated))]
            for entry, stamp in zip(batch["dates"], stamps, strict=True):
                entry["new"] = stamp
            self.dates_written = self._set_dates(
                progress, [(e["key"], {str(t): e["new"] for _, t in DATE_TAGS}, e["new"]) for e in batch["dates"]]
            )
        batch["status"] = "done"
        self.save()
        return len(items)

    def _old_dates(self, key: str) -> dict:
        photo = self.photos[key]
        path = self.folder / photo.current
        try:
            tags = read_dates(path) if _is_jpeg(path) else None
        except Exception:
            tags = None  # EXIF unreadable: only the file date is changed
        return {"key": key, "tags": tags, "mtime": path.stat().st_mtime, "taken": photo.taken}

    def _set_dates(
        self, progress: ProgressFn | None, changes: list[tuple[str, dict | None, str | float]]
    ) -> tuple[int, int]:
        """Write date tags (when given) and the file date; keep each photo's key.

        ``changes`` holds (key, tags or None, file date as EXIF text or a timestamp).
        Returns (photos whose EXIF changed, photos where only the file date changed).
        """
        exif_done = file_only = 0
        for n, (key, tags, when) in enumerate(changes, 1):
            photo = self.photos[key]
            if progress:
                progress(n, len(changes), f"Gravando a data de {photo.current}")
            path = self.folder / photo.current
            wrote = False
            if tags is not None and _is_jpeg(path):
                try:
                    self.aliases[write_dates(path, tags)] = key  # at once: the content changed
                    wrote = True
                    taken = tags.get(str(piexif.ExifIFD.DateTimeOriginal))
                    photo.taken = taken or ""
                except Exception:
                    wrote = False
            stamp = parse_taken(when).timestamp() if isinstance(when, str) else float(when)
            os.utime(path, (stamp, stamp))
            stat = path.stat()
            photo.size, photo.mtime = stat.st_size, stat.st_mtime
            if wrote:
                exif_done += 1
            else:
                file_only += 1
            if n % 50 == 0:
                self.save()
        return exif_done, file_only

    def _rename_two_phase(self, pairs: list[tuple[str, str]]) -> None:
        for i, (src, dst) in enumerate(pairs):
            os.rename(self.folder / src, self.folder / _tmp_name(i, dst))
        for i, (_, dst) in enumerate(pairs):
            os.rename(self.folder / _tmp_name(i, dst), self.folder / dst)

    def can_undo(self) -> bool:
        return any(b.get("status") == "done" for b in self.history)

    def last_step_is_order(self) -> bool:
        last = next((b for b in reversed(self.history) if b.get("status") == "done"), None)
        return bool(last) and last.get("type") == "order"

    def last_step_has_dates(self) -> bool:
        last = next((b for b in reversed(self.history) if b.get("status") == "done"), None)
        return bool(last) and bool(last.get("dates"))

    def undo(self, progress: ProgressFn | None = None) -> int:
        """Reverse the last step: a rename batch or an order change."""
        self._ensure_scanned()
        while self.history and self.history[-1].get("status") != "done":
            self.history.pop()
        if not self.history:
            return 0
        batch = self.history[-1]
        if batch.get("type") == "order":
            self.order = batch["order"]
            self.history.pop()
            self.save()
            return 1
        by_name = {p.current: p for p in self.photos.values()}
        pairs = [(dst, src) for src, dst in batch["renames"] if dst in by_name]
        if batch["renames"] and not pairs:
            return 0  # files were renamed elsewhere; keep the step rather than lose it
        batch["status"] = "undoing"
        self.save()
        old = [e for e in batch.get("dates", []) if e["key"] in self.photos]
        if old:
            self._set_dates(
                progress, [(e["key"], e["tags"] if e["tags"] is not None else None, e["mtime"]) for e in old]
            )
            for e in old:
                self.photos[e["key"]].taken = e["taken"]
        self._rename_two_phase(pairs)
        for cur, prev in pairs:
            by_name[cur].current = prev
        if "order" in batch:
            self.order = batch["order"]
        self.history.pop()
        self.save()
        return len(pairs) or len(old)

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

    def face_thumbnail(self, key: str, face: int, size: int = 72) -> Image.Image:
        """Square crop around one face, for the list of people."""
        photo = self.photos[key]
        cache = self.thumbs_dir / f"{key}_face{face}_{size}.jpg"
        if cache.exists():
            with Image.open(cache) as img:
                return img.copy()
        img = load_image(self.folder / photo.current)
        x1, y1, x2, y2 = photo.faces[face].bbox
        pad = 0.35 * max(x2 - x1, y2 - y1)
        box = (max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad))
        img = ImageOps.fit(img.crop(tuple(int(v) for v in box)), (size, size))
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        img.save(cache, "JPEG", quality=85)
        return img

    def photo_thumbnail(self, key: str, marks: list[tuple[int, int]], size: int = 180) -> Image.Image:
        """Whole photo shrunk to fit ``size``, with a labeled box on each recognized person."""
        photo = self.photos[key]
        tag = "-".join(f"{i}p{n}" for i, n in marks)
        cache = self.thumbs_dir / f"{key}_{size}_{tag or 'none'}.jpg"
        if cache.exists():
            with Image.open(cache) as img:
                return img.copy()
        path = self.folder / photo.current
        img = load_image(path)
        img.thumbnail((size, size))
        if marks and photo.faces:
            scale = img.width / load_image_size(path)[0]
            draw = ImageDraw.Draw(img)
            width = max(2, size // 70)
            for i, n in marks:
                x1, y1, x2, y2 = (v * scale for v in photo.faces[i].bbox)
                draw.rectangle((x1, y1, x2, y2), outline=(26, 115, 232), width=width)
                label = f"P{n}"
                tx, ty = x1, max(0, y1 - 14)
                box = draw.textbbox((tx, ty), label)
                draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(26, 115, 232))
                draw.text((tx, ty), label, fill=(255, 255, 255))
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        img.save(cache, "JPEG", quality=85)
        return img


def move_block(keys: list[str], selected: set[str], position: int) -> list[str]:
    """Move the selected photos, in their current order, so the first lands at
    ``position`` (1-based) of the result; past the end means the end."""
    moving = [k for k in keys if k in selected]
    rest = [k for k in keys if k not in selected]
    at = min(max(position, 1), len(rest) + 1) - 1
    return rest[:at] + moving + rest[at:]


def _image_distance(photos: list[Photo]) -> np.ndarray:
    """0 (same picture) .. 1 between the tiny look descriptors of the photos."""
    looks = np.stack([p.look if p.look is not None else np.zeros(LOOK_SIDE**2 * 3, np.float32) for p in photos])
    return np.clip((1.0 - looks @ looks.T) / 2.0, 0.0, 1.0)


def _chain(items: list[int], dist: np.ndarray) -> list[int]:
    """Open path through ``items``: greedy nearest neighbour from the first, then 2-opt."""
    if len(items) <= 2:
        return list(items)
    d = dist[np.ix_(items, items)]
    n = len(items)
    seen = np.zeros(n, dtype=bool)
    path = [0]
    seen[0] = True
    for _ in range(n - 1):
        row = np.where(seen, np.inf, d[path[-1]])
        nxt = int(np.argmin(row))  # ties: lowest index = first by name
        path.append(nxt)
        seen[nxt] = True
    path = np.array(path)
    for _ in range(8):  # 2-opt: reverse a stretch when it shortens the path
        improved = False
        for i in range(n - 2):
            a, b = path[i], path[i + 1]
            js = np.arange(i + 2, n)
            c = path[js]
            nxt = np.append(path[js[:-1] + 1], -1)
            before = d[a, b] + np.where(nxt >= 0, d[c, np.maximum(nxt, 0)], 0.0)
            after = d[a, c] + np.where(nxt >= 0, d[b, np.maximum(nxt, 0)], 0.0)
            gain = before - after
            j = int(np.argmax(gain))
            if gain[j] > 1e-9:
                path[i + 1 : js[j] + 1] = path[i + 1 : js[j] + 1][::-1]
                improved = True
        if not improved:
            break
    return [items[k] for k in path]


def _face_tree(emb: np.ndarray) -> np.ndarray | None:
    """Average-linkage tree over cosine distance; cutting it at a threshold gives the people."""
    if len(emb) < 2:
        return None
    from scipy.cluster.hierarchy import linkage  # far lighter to import than scikit-learn

    return linkage(emb, "average", metric="cosine")


def _cluster(tree: np.ndarray | None, n: int, threshold: float) -> list[int]:
    if tree is None:
        return [0] * n
    from scipy.cluster.hierarchy import fcluster

    return [int(x) for x in fcluster(tree, t=threshold, criterion="distance")]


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
