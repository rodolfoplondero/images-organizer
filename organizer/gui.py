"""Tkinter window for the photo organizer (interface in Brazilian Portuguese)."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import ImageTk

from .core import DEFAULT_THRESHOLD, InsightFaceDetector, Library, PlanResult, Proposal, move_block

THUMB = 150
# Slider 0..100 ("rigor"): higher rigor = smaller distance threshold = more people told apart.
T_MAX, T_MIN = 0.75, 0.35
SELECTED, DROP, IDLE = "#1a73e8", "#f29900", "#ddd"
PERSON_HINT = (
    "Fotos da pessoa escolhida à esquerda; o número é a posição na ordem. "
    "Botão direito (Ctrl+M) move as fotos marcadas para a posição N. Duplo clique abre a foto."
)
HINT = (
    "Ordem sugerida: cada foto seguida da mais parecida (pessoas, posição dos rostos e imagem). "
    "Clique para marcar (Ctrl ou Shift para várias) e arraste, ou use o botão direito (Ctrl+M) para "
    "mover para a posição N. Duplo clique abre a foto."
)


def rigor_to_threshold(rigor: float) -> float:
    return T_MAX - (T_MAX - T_MIN) * rigor / 100.0


def threshold_to_rigor(threshold: float) -> float:
    return (T_MAX - threshold) * 100.0 / (T_MAX - T_MIN)


def parse_user_date(text: str) -> datetime | None:
    """Date typed as dd/mm/aaaa hh:mm (seconds and time optional)."""
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y"):
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    return None


class ApplyDialog(tk.Toplevel):
    """Confirms Aplicar and asks the date of the first photo for Google Fotos."""

    def __init__(self, parent: tk.Misc, message: str, default: datetime | None):
        super().__init__(parent)
        self.title("Aplicar")
        self.transient(parent)
        self.resizable(False, False)
        self.ok = False
        self.start: datetime | None = None
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=message, justify="left", wraplength=460).pack(anchor="w")
        self.use = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            frame,
            text="Gravar datas em sequência, para o Google Fotos mostrar esta ordem",
            variable=self.use,
            command=self._toggle,
        ).pack(anchor="w", pady=(12, 4))
        row = ttk.Frame(frame)
        row.pack(anchor="w", padx=(22, 0))
        ttk.Label(row, text="Data e hora da 1ª foto:").pack(side="left")
        start = default or datetime.now().replace(second=0, microsecond=0)
        self.date_var = tk.StringVar(value=start.strftime("%d/%m/%Y %H:%M"))
        self.entry = ttk.Entry(row, textvariable=self.date_var, width=18)
        self.entry.pack(side="left", padx=6)
        ttk.Label(
            frame,
            text=(
                "Formato dd/mm/aaaa hh:mm. Cada foto seguinte fica 1 segundo depois. "
                "Fotos JPEG recebem a data dentro do arquivo (EXIF, sem mexer na imagem); "
                "as outras, só a data do arquivo. Desfazer volta as datas antigas."
            ),
            foreground="#666",
            justify="left",
            wraplength=460,
        ).pack(anchor="w", padx=(22, 0), pady=(4, 0))
        self.error = ttk.Label(frame, text="", foreground="#c5221f")
        self.error.pack(anchor="w", padx=(22, 0))
        buttons = ttk.Frame(frame)
        buttons.pack(anchor="e", pady=(10, 0))
        ttk.Button(buttons, text="Aplicar", command=self._confirm).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancelar", command=self.destroy).pack(side="left")
        self.bind("<Return>", lambda e: self._confirm())
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()
        self.entry.focus_set()
        self.wait_window()

    def _toggle(self) -> None:
        self.entry.state(["!disabled"] if self.use.get() else ["disabled"])
        self.error.configure(text="")

    def _confirm(self) -> None:
        if self.use.get():
            self.start = parse_user_date(self.date_var.get())
            if self.start is None:
                self.error.configure(text="Data inválida. Use dd/mm/aaaa hh:mm, por exemplo 26/07/2026 15:00.")
                return
        self.ok = True
        self.destroy()


class ThumbLoader:
    """Builds thumbnails in a worker thread; Tk images are made on the main thread."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.jobs: queue.LifoQueue = queue.LifoQueue()  # newest first: what is on screen now
        self.done: queue.Queue = queue.Queue()
        self.generation = 0
        threading.Thread(target=self._work, daemon=True).start()
        self._poll()

    def request(self, lib: Library, key: str, marks: list, size: int, callback, face: int | None = None) -> None:
        """Whole photo with boxed people, or (face given) a square crop of that face."""
        self.jobs.put((self.generation, lib, key, list(marks), size, callback, face))

    def cancel_all(self) -> None:
        self.generation += 1

    def _work(self) -> None:
        while True:
            gen, lib, key, marks, size, callback, face = self.jobs.get()
            if gen != self.generation:
                continue
            try:
                if face is None:
                    img = lib.photo_thumbnail(key, marks, size)
                else:
                    img = lib.face_thumbnail(key, face, size)
            except Exception:
                continue
            self.done.put((gen, img, callback))

    def _poll(self) -> None:
        try:
            for _ in range(12):  # a few per tick keeps scrolling smooth
                gen, img, callback = self.done.get_nowait()
                if gen == self.generation:
                    try:
                        callback(ImageTk.PhotoImage(img))
                    except tk.TclError:
                        pass  # widget already destroyed
        except queue.Empty:
            pass
        self.root.after(30, self._poll)


class ScrollFrame(ttk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, event) -> None:
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def clear(self) -> None:
        for child in self.inner.winfo_children():
            child.destroy()
        self.canvas.yview_moveto(0)


class Gallery(ttk.Frame):
    """Photo grid drawn as items on one canvas, so hundreds of photos scroll smoothly."""

    def __init__(self, parent, on_scroll, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg="#f4f4f4")
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._scrolled)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")
        self.on_scroll = on_scroll
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _scrolled(self, first, last) -> None:
        self.bar.set(first, last)
        self.on_scroll()

    def _wheel(self, event) -> None:
        self.canvas.yview_scroll(int(-event.delta / 120) * 3, "units")

    def clear(self) -> None:
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, 0, 0))
        self.canvas.yview_moveto(0)


class Cell:
    """Canvas items of one photo: frame, picture area, number, picture, file name."""

    def __init__(self, key: str):
        self.key = key
        self.rect = self.area = self.number = self.pic = self.name = 0


class App:
    def __init__(self, root: tk.Tk, folder: str | None = None):
        self.root = root
        self.lib: Library | None = None
        self.detector = InsightFaceDetector()
        self.proposal: Proposal | None = None
        self.keys: list[str] = []  # order shown on screen
        self.cells: dict[str, Cell] = {}
        self.selected: set[str] = set()
        self.anchor: str | None = None  # last clicked photo, for Shift+click ranges
        self.drag: dict | None = None
        self.drop_cell: Cell | None = None
        self.columns = 0
        self.images: dict[str, ImageTk.PhotoImage] = {}  # thumbnails on or near the screen
        self.pending: set[str] = set()  # thumbnails asked for, not back yet
        self.people_images: list[ImageTk.PhotoImage] = []
        self._load_job = None
        self.worker: threading.Thread | None = None
        self._renaming = False
        self.stop_flag = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.thumbs = ThumbLoader(root)
        self.blanks: dict[int, tk.PhotoImage] = {}
        self.view = tk.StringVar(value="order")  # "order" or "person"
        self.person: int | None = None  # person shown in the "person" view
        self.person_cards: dict[int, tk.Frame] = {}

        root.title("Organizar Fotos")
        self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)  # screen scale factor
        self.thumb = int(THUMB * self.k)
        root.geometry(f"{int(1180 * self.k)}x{int(780 * self.k)}")
        root.minsize(int(760 * self.k), int(480 * self.k))
        self._build()
        self._set_busy(False)
        self.root.after(100, self._poll_events)
        if folder:
            self._open_folder(folder)

    # ------------------------------------------------------------------ layout

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Pasta:").pack(side="left")
        self.folder_var = tk.StringVar(value="(nenhuma)")
        ttk.Label(top, textvariable=self.folder_var, width=60, relief="sunken", anchor="w").pack(
            side="left", padx=6, fill="x", expand=True
        )
        self.btn_choose = ttk.Button(top, text="Escolher pasta…", command=self._choose_folder)
        self.btn_choose.pack(side="left", padx=2)
        self.btn_analyze = ttk.Button(top, text="Analisar", command=self._analyze_or_stop)
        self.btn_analyze.pack(side="left", padx=2)

        bar = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        bar.pack(fill="x")
        ttk.Label(bar, text="Rigor:").pack(side="left")
        ttk.Label(bar, text="junta mais", foreground="#666").pack(side="left", padx=(6, 2))
        self.rigor = tk.DoubleVar(value=threshold_to_rigor(DEFAULT_THRESHOLD))
        self.scale = ttk.Scale(bar, from_=0, to=100, variable=self.rigor, length=180)
        self.scale.pack(side="left")
        self.scale.bind("<ButtonRelease-1>", lambda e: self._regroup())
        ttk.Label(bar, text="separa mais", foreground="#666").pack(side="left", padx=(2, 12))
        self.btn_reset = ttk.Button(bar, text="Refazer sugestão", command=self._reset_order)
        self.btn_reset.pack(side="left", padx=2)
        self.btn_simulate = ttk.Button(bar, text="Simular", command=self._simulate)
        self.btn_simulate.pack(side="left", padx=(12, 2))
        self.btn_apply = ttk.Button(bar, text="Aplicar", command=self._apply)
        self.btn_apply.pack(side="left", padx=2)
        self.btn_undo = ttk.Button(bar, text="Desfazer última ação", command=self._undo)
        self.btn_undo.pack(side="left", padx=(12, 2))
        self.btn_restore = ttk.Button(bar, text="Restaurar nomes originais", command=self._restore)
        self.btn_restore.pack(side="left", padx=2)

        status = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        status.pack(fill="x")
        self.status_var = tk.StringVar(value="Escolha a pasta das fotos e clique em Analisar.")
        ttk.Label(status, textvariable=self.status_var, anchor="w").pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(status, length=220, mode="determinate")
        self.progress.pack(side="right")
        self.hint = ttk.Label(
            self.root, text=HINT, foreground="#555", padding=(8, 0, 8, 6), wraplength=int(1100 * self.k)
        )
        self.hint.pack(fill="x")
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)
        self.people_panel = ScrollFrame(body, padding=(8, 0, 0, 8))
        self.people_panel.canvas.configure(width=int(150 * self.k))
        self.gallery = Gallery(body, self._schedule_load, padding=(8, 0, 8, 8))
        self.gallery.pack(side="right", fill="both", expand=True)
        self._build_menu()
        canvas = self.gallery.canvas
        canvas.bind("<Configure>", lambda e: self._layout(), add="+")
        canvas.bind("<ButtonPress-1>", self._canvas_press)
        canvas.bind("<B1-Motion>", self._motion)
        canvas.bind("<ButtonRelease-1>", self._release)
        canvas.bind("<Double-Button-1>", self._canvas_double)
        canvas.bind("<Button-3>", self._context)

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)
        self.root.configure(menu=menu)
        arquivo = tk.Menu(menu, tearoff=False)
        arquivo.add_command(label="Escolher pasta…", command=self._idle(self._choose_folder), accelerator="Ctrl+O")
        arquivo.add_command(label="Analisar", command=self._analyze_or_stop, accelerator="F5")
        arquivo.add_separator()
        arquivo.add_command(label="Sair", command=self.root.destroy)
        menu.add_cascade(label="Arquivo", menu=arquivo)
        editar = tk.Menu(menu, tearoff=False)
        editar.add_command(label="Desfazer última ação", command=self._undo_if_possible, accelerator="Ctrl+Z")
        editar.add_command(label="Refazer sugestão", command=self._reset_if_possible)
        editar.add_command(
            label="Mover seleção para posição…", command=self._idle(self._ask_position, True), accelerator="Ctrl+M"
        )
        editar.add_separator()
        editar.add_command(label="Simular", command=self._idle(self._simulate, need_keys=True))
        editar.add_command(label="Aplicar", command=self._idle(self._apply, need_keys=True))
        editar.add_command(label="Restaurar nomes originais", command=self._idle(self._restore))
        menu.add_cascade(label="Editar", menu=editar)
        exibir = tk.Menu(menu, tearoff=False)
        exibir.add_radiobutton(
            label="Ordem sugerida", variable=self.view, value="order", command=self._view_changed, accelerator="Ctrl+1"
        )
        exibir.add_radiobutton(
            label="Por rosto", variable=self.view, value="person", command=self._view_changed, accelerator="Ctrl+2"
        )
        menu.add_cascade(label="Exibir", menu=exibir)
        self.root.bind_all("<Control-o>", lambda e: self._idle(self._choose_folder)())
        self.root.bind_all("<F5>", lambda e: self.lib and self._analyze_or_stop())
        self.root.bind_all("<Control-z>", lambda e: self._undo_if_possible())
        self.root.bind_all("<Control-m>", lambda e: self._idle(self._ask_position, True)())
        self.root.bind_all("<Control-Key-1>", lambda e: self._set_view("order"))
        self.root.bind_all("<Control-Key-2>", lambda e: self._set_view("person"))

    def _busy(self) -> bool:
        # A rename stays busy until its result is shown, not only while its thread runs.
        return self._renaming or bool(self.worker and self.worker.is_alive())

    def _idle(self, action, need_keys: bool = False):
        """Menu command that does nothing while an analysis or rename is running."""

        def run() -> None:
            if self._busy() or (need_keys and not self.keys):
                return
            if action != self._choose_folder and not self.lib:
                return
            action()

        return run

    def _undo_if_possible(self) -> None:
        if self.lib and not self._busy() and self.lib.can_undo():
            self._undo()

    def _reset_if_possible(self) -> None:
        if self.lib and not self._busy() and self.lib.order is not None:
            self._reset_order()

    def _set_view(self, view: str) -> None:
        self.view.set(view)
        self._view_changed()

    def _view_changed(self) -> None:
        self.hint.configure(text=PERSON_HINT if self.view.get() == "person" else HINT)
        if self.view.get() == "person":
            self.people_panel.pack(side="left", fill="y", before=self.gallery)
        else:
            self.people_panel.pack_forget()
        self.selected &= set(self._visible())  # never move photos that are not on screen
        self._paint_people()
        self._layout(force=True)
        self.gallery.canvas.yview_moveto(0)
        self._view_status()

    def _view_status(self) -> None:
        if not self.proposal:
            return
        if self.view.get() == "person" and self.person is not None:
            n = len(self.proposal.by_person().get(self.person, []))
            self.status_var.set(
                f"P{self.person}: {n} foto{'s' if n != 1 else ''} (número = posição na ordem). "
                "Botão direito move para a posição N."
            )
        elif self.view.get() == "order":
            kind = "ajustada por você" if self.proposal.manual else "sugerida"
            self.status_var.set(f"{len(self.keys)} fotos, ordem {kind}.")

    def _render_people(self) -> None:
        """Left panel of the "person" view: one card per recognized person."""
        self.people_panel.clear()
        self.people_images = []
        self.person_cards = {}
        groups = self.proposal.by_person() if self.proposal else {}
        if self.person not in groups:
            self.person = next(iter(groups), None)
        size = int(72 * self.k)
        for num, keys in groups.items():
            # The largest face of this person is the clearest picture of them.
            best = max(
                ((k, i) for k in keys for i, n in self.proposal.marks[k] if n == num),
                key=lambda ki: self.lib.photos[ki[0]].faces[ki[1]].side,
            )
            card = tk.Frame(self.people_panel.inner, padx=4, pady=4, highlightthickness=3, highlightbackground=IDLE)
            card.pack(fill="x", pady=2)
            pic = tk.Label(card, image=self._blank(size), bg="#eee", cursor="hand2")
            pic.pack(side="left")
            text = ttk.Label(card, text=f"P{num}\n{len(keys)} foto{'s' if len(keys) != 1 else ''}", padding=(6, 0))
            text.pack(side="left")
            for w in (card, pic, text):
                w.bind("<Button-1>", lambda e, n=num: self._choose_person(n))
            self.person_cards[num] = card

            def show(photo, label=pic):
                self.people_images.append(photo)
                label.configure(image=photo)

            self.thumbs.request(self.lib, best[0], [], size, show, face=best[1])
        self._paint_people()

    def _paint_people(self) -> None:
        for num, card in self.person_cards.items():
            card.configure(highlightbackground=SELECTED if num == self.person else IDLE)

    def _choose_person(self, num: int) -> None:
        self.person = num
        self.selected = set()
        self._paint_people()
        self._layout(force=True)
        self.gallery.canvas.yview_moveto(0)
        self._view_status()

    def _visible(self) -> list[str]:
        if self.view.get() == "person" and self.proposal:
            return self.proposal.by_person().get(self.person, [])
        return self.keys

    def _set_busy(self, busy: bool) -> None:
        has_lib = self.lib is not None
        ready = has_lib and not busy and bool(self.keys)
        self.btn_choose.state(["disabled"] if busy else ["!disabled"])
        self.btn_analyze.configure(text="Parar" if busy else "Analisar")
        self.btn_analyze.state(["!disabled"] if has_lib else ["disabled"])
        for b in (self.btn_simulate, self.btn_apply):
            b.state(["!disabled"] if ready else ["disabled"])
        manual = ready and self.lib.order is not None
        self.btn_reset.state(["!disabled"] if manual else ["disabled"])
        can_undo = has_lib and not busy and self.lib.can_undo()
        self.btn_undo.state(["!disabled"] if can_undo else ["disabled"])
        renamed = has_lib and not busy and any(p.current != p.original for p in self.lib.photos.values())
        self.btn_restore.state(["!disabled"] if renamed else ["disabled"])
        self.scale.state(["disabled"] if busy or not ready else ["!disabled"])

    # ------------------------------------------------------------------ folder

    def _choose_folder(self) -> None:
        folder = filedialog.askdirectory(title="Pasta com as fotos")
        if folder:
            self._open_folder(folder)

    def _open_folder(self, folder: str) -> None:
        try:
            self.lib = Library(folder)
        except Exception as exc:
            messagebox.showerror("Erro", f"Não consegui abrir a pasta:\n{exc}")
            return
        self.folder_var.set(os.path.normpath(folder))
        self.proposal = None
        self.keys = []
        self.cells = {}
        self.images = {}
        self.pending = set()
        self.thumbs.cancel_all()
        self.gallery.clear()
        self.status_var.set(f"{len(self.lib.image_files())} fotos na pasta. Clique em Analisar.")
        self._set_busy(False)

    # ---------------------------------------------------------------- analysis

    def _analyze_or_stop(self) -> None:
        if self.worker and self.worker.is_alive():
            self.stop_flag.set()
            self.status_var.set("Parando depois da foto atual…")
            return
        self.stop_flag.clear()
        self._set_busy(True)
        self.worker = threading.Thread(target=self._analysis_job, daemon=True)
        self.worker.start()

    def _analysis_job(self) -> None:
        lib = self.lib

        def progress(n, total, text):
            self.events.put(("progress", n, total, text))

        try:
            lib.scan(progress)
            if lib.pending_analysis():
                self.events.put(("status", "Carregando o modelo de rostos (na 1ª vez baixa ~300 MB)…"))
                self.detector.load()
            lib.analyze(self.detector, progress, self.stop_flag.is_set)
            self.events.put(("analysis_done",))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    _, n, total, text = event
                    self.progress.configure(maximum=max(total, 1), value=n)
                    self.status_var.set(f"{text} ({n}/{total})")
                elif kind == "status":
                    self.status_var.set(event[1])
                elif kind == "analysis_done":
                    self._after_analysis()
                elif kind == "rename_done":
                    self._after_rename(event[1], event[2])
                elif kind == "rename_failed":
                    self._after_rename(None, error=event[1])
                elif kind == "error":
                    self._set_busy(False)
                    messagebox.showerror("Erro na análise", event[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _after_analysis(self) -> None:
        self.progress.configure(value=0)
        lib = self.lib
        missing = len(lib.pending_analysis())
        self._regroup(refresh_status=False)
        parts = [f"{len(self.keys)} fotos em ordem"]
        if missing:
            parts.append(f"{missing} ainda não analisadas (clique em Analisar para continuar)")
        if lib.duplicates:
            parts.append(f"{len(lib.duplicates)} arquivos repetidos ignorados")
        self.status_var.set(" · ".join(parts) + ".")
        self._set_busy(False)

    # ------------------------------------------------------------------- grid

    def _regroup(self, refresh_status: bool = True) -> None:
        if not self.lib:
            return
        threshold = rigor_to_threshold(self.rigor.get())
        self.proposal = self.lib.propose(threshold)
        self.keys = list(self.proposal.keys)
        self.selected &= set(self.keys)
        self._render()
        if refresh_status:
            self._view_status()
        self._set_busy(False)

    def _render(self) -> None:
        self.thumbs.cancel_all()
        self.gallery.clear()
        self.images = {}
        self.pending = set()
        self.cells = {}
        self.columns = 0
        canvas = self.gallery.canvas
        bold, small = ("Segoe UI", 9, "bold"), ("Segoe UI", 9)
        for key in self.keys:
            c = Cell(key)
            tag = "k" + key
            name = self.lib.photos[key].original
            short = name if len(name) <= 24 else name[:21] + "…"
            c.rect = canvas.create_rectangle(
                0, 0, 0, 0, outline=IDLE, width=max(2, int(3 * self.k)), fill="white", tags=tag
            )
            c.area = canvas.create_rectangle(0, 0, 0, 0, outline="", fill="#e8e8e8", tags=tag)
            c.number = canvas.create_text(0, 0, font=bold, anchor="n", tags=tag)
            c.pic = canvas.create_image(0, 0, anchor="center", tags=tag)
            c.name = canvas.create_text(0, 0, text=short, font=small, fill="#444", anchor="n", tags=tag)
            self.cells[key] = c
        self._render_people()
        self._layout(force=True)

    def _box(self) -> tuple[int, int, int, int]:
        """Cell width, cell height, margin and top of the picture inside a cell."""
        k = self.k
        top = int(26 * k)
        return self.thumb + int(22 * k), top + self.thumb + int(30 * k), int(6 * k), top

    def _layout(self, force: bool = False) -> None:
        """Place cells in reading order; called after a move or when the window resizes."""
        if not self.cells:
            return
        canvas = self.gallery.canvas
        cw, ch, m, top = self._box()
        width = canvas.winfo_width()
        cols = max(1, (width - 2 * m) // cw)
        if cols == self.columns and not force:
            return
        self.columns = cols
        digits = max(4, len(str(len(self.keys))))
        visible = self._visible()
        shown = set(visible)
        position = {k: i for i, k in enumerate(self.keys)}
        for key in self.cells:
            if key not in shown:
                canvas.itemconfigure("k" + key, state="hidden")
        t = self.thumb
        for i, key in enumerate(visible):
            c = self.cells[key]
            x0, y0 = m + (i % cols) * cw, m + (i // cols) * ch
            cx = x0 + cw / 2
            canvas.itemconfigure("k" + key, state="normal")
            canvas.coords(c.rect, x0 + 3, y0 + 3, x0 + cw - 3, y0 + ch - 3)
            canvas.coords(c.area, cx - t / 2, y0 + top, cx + t / 2, y0 + top + t)
            canvas.coords(c.number, cx, y0 + int(7 * self.k))
            canvas.coords(c.pic, cx, y0 + top + t / 2)
            canvas.coords(c.name, cx, y0 + top + t + int(5 * self.k))
            canvas.itemconfigure(c.number, text=f"{position[key] + 1:0{digits}d}")
            canvas.itemconfigure(c.rect, outline=SELECTED if key in self.selected else IDLE)
        rows = -(-len(visible) // cols)
        canvas.configure(scrollregion=(0, 0, width, 2 * m + rows * ch), yscrollincrement=max(1, ch // 6))
        self._schedule_load()

    def _schedule_load(self) -> None:
        if not self._load_job:
            self._load_job = self.root.after(40, self._load_visible)

    def _load_visible(self) -> None:
        """Thumbnails only for the rows on screen (plus a little), freeing far-away ones."""
        self._load_job = None
        if not self.cells or not self.columns or not self.proposal:
            return
        canvas = self.gallery.canvas
        cw, ch, m, _ = self._box()
        cols = self.columns
        top = canvas.canvasy(0)
        r0 = max(0, int((top - m) // ch))
        r1 = int((top + canvas.winfo_height() - m) // ch)
        visible = self._visible()
        keep = set(visible[max(0, r0 - 8) * cols : (r1 + 9) * cols])
        for key in [k for k in self.images if k not in keep]:
            del self.images[key]
            canvas.itemconfigure(self.cells[key].pic, image="")
        # Rows on screen first (the loader takes the newest request first).
        wanted = visible[max(0, r0 - 2) * cols : (r1 + 3) * cols]
        on_screen = set(visible[r0 * cols : (r1 + 1) * cols])
        for key in sorted(wanted, key=lambda k: k in on_screen):
            if key in self.images or key in self.pending:
                continue
            self.pending.add(key)
            self.thumbs.request(
                self.lib,
                key,
                self.proposal.marks.get(key, []),
                self.thumb,
                lambda photo, k=key: self._thumb_ready(k, photo),
            )

    def _thumb_ready(self, key: str, photo) -> None:
        self.pending.discard(key)
        if key in self.cells:
            self.images[key] = photo
            self.gallery.canvas.itemconfigure(self.cells[key].pic, image=photo)

    # ------------------------------------------------------- select and drag

    def _canvas_press(self, event) -> None:
        self.gallery.canvas.focus_set()
        cell = self._cell_at(event.x_root, event.y_root)
        if cell:
            self._press(cell, event)
        elif not event.state & 0x0005:
            self.selected = set()
            self._paint_selection()

    def _canvas_double(self, event) -> None:
        cell = self._cell_at(event.x_root, event.y_root)
        if cell:
            self._open_photo(self.lib.photos[cell.key].current)

    def _press(self, cell: Cell, event) -> None:
        ctrl = bool(event.state & 0x0004)
        shift = bool(event.state & 0x0001)
        visible = self._visible()
        if shift and self.anchor in visible:
            a, b = sorted((visible.index(self.anchor), visible.index(cell.key)))
            self.selected |= set(visible[a : b + 1])
        elif ctrl:
            self.selected ^= {cell.key}
            self.anchor = cell.key
        elif cell.key not in self.selected:
            self.selected = {cell.key}
            self.anchor = cell.key
        self.drag = {"cell": cell, "x": event.x_root, "y": event.y_root, "moving": False, "plain": not (ctrl or shift)}
        self._paint_selection()

    def _motion(self, event) -> None:
        if not self.drag or not self.selected or self.view.get() != "order" or self._busy():
            return
        if not self.drag["moving"]:
            if abs(event.x_root - self.drag["x"]) + abs(event.y_root - self.drag["y"]) < 8:
                return
            self.drag["moving"] = True
            self.root.configure(cursor="fleur")
            self._autoscroll()
        self.drag["x"], self.drag["y"] = event.x_root, event.y_root
        self._highlight_drop()

    def _outline(self, key: str) -> str:
        return SELECTED if key in self.selected else IDLE

    def _highlight_drop(self) -> None:
        target = self._cell_at(self.drag["x"], self.drag["y"])
        if target is not self.drop_cell:
            canvas = self.gallery.canvas
            if self.drop_cell and self.drop_cell.key in self.cells:
                canvas.itemconfigure(self.drop_cell.rect, outline=self._outline(self.drop_cell.key))
            self.drop_cell = target
            if target:
                canvas.itemconfigure(target.rect, outline=DROP)

    def _release(self, event) -> None:
        drag, self.drag = self.drag, None
        self.root.configure(cursor="")
        self.drop_cell = None
        target = self._cell_at(event.x_root, event.y_root)
        if not drag:
            return
        if not drag["moving"]:
            if drag["plain"]:  # a plain click on an already selected photo selects only it
                self.selected = {drag["cell"].key}
                self.anchor = drag["cell"].key
                self._paint_selection()
            return
        if target is None:
            self._paint_selection()
            return
        canvas = self.gallery.canvas
        x0, _, x1, _ = canvas.coords(target.rect)
        after = canvas.canvasx(event.x_root - canvas.winfo_rootx()) > (x0 + x1) / 2
        self._move_selected(target.key, after)

    def _move_selected(self, target: str, after: bool) -> None:
        moving = [k for k in self.keys if k in self.selected]
        if target in self.selected:
            self._paint_selection()
            return
        rest = [k for k in self.keys if k not in self.selected]
        at = rest.index(target) + (1 if after else 0)
        self._set_order(rest[:at] + moving + rest[at:], scroll=False)

    def _set_order(self, keys: list[str], scroll: bool = True) -> None:
        moving = [k for k in keys if k in self.selected]
        if keys == self.keys or not moving:
            self._paint_selection()
            return
        self.keys = keys
        self.lib.set_order(self.keys)
        self._layout(force=True)
        if scroll:
            self._scroll_to(moving[0])
        n = len(moving)
        self.status_var.set(
            f"{n} foto{'s' if n != 1 else ''} movida{'s' if n != 1 else ''} para a posição "
            f"{self.keys.index(moving[0]) + 1}. Clique em Aplicar para renomear os arquivos."
        )
        self._set_busy(False)

    def _move_to(self, position: int) -> None:
        self._set_order(move_block(self.keys, self.selected, position))

    def _ask_position(self) -> None:
        if not self.selected:
            messagebox.showinfo("Mover para posição", "Clique numa foto (Ctrl ou Shift para várias) e tente de novo.")
            return
        first = min(self.keys.index(k) for k in self.selected) + 1
        n = len(self.selected)
        value = simpledialog.askinteger(
            "Mover para posição",
            f"Nova posição para {n} foto{'s' if n != 1 else ''} (1 a {len(self.keys)}):",
            parent=self.root,
            minvalue=1,
            maxvalue=len(self.keys),
            initialvalue=first,
        )
        if value:
            self._move_to(value)

    def _context(self, event) -> None:
        cell = self._cell_at(event.x_root, event.y_root)
        if not cell or self._busy():
            return
        if cell.key not in self.selected:
            self.selected = {cell.key}
            self.anchor = cell.key
            self._paint_selection()
        n = len(self.selected)
        menu = tk.Menu(self.root, tearoff=False)
        what = f"{n} foto{'s' if n != 1 else ''}"
        menu.add_command(
            label=f"Mover para posição… ({what})", command=self._idle(self._ask_position, True), accelerator="Ctrl+M"
        )
        menu.add_command(label="Mover para o início", command=self._idle(lambda: self._move_to(1), True))
        menu.add_command(label="Mover para o fim", command=self._idle(lambda: self._move_to(len(self.keys)), True))
        menu.add_separator()
        menu.add_command(label="Abrir foto", command=lambda: self._open_photo(self.lib.photos[cell.key].current))
        menu.tk_popup(event.x_root, event.y_root)

    def _paint_selection(self) -> None:
        canvas = self.gallery.canvas
        for key, c in self.cells.items():
            canvas.itemconfigure(c.rect, outline=self._outline(key))

    def _cell_at(self, x: int, y: int) -> Cell | None:
        canvas = self.gallery.canvas
        px, py = x - canvas.winfo_rootx(), y - canvas.winfo_rooty()
        if not self.columns or not (0 <= px < canvas.winfo_width() and 0 <= py < canvas.winfo_height()):
            return None
        cw, ch, m, _ = self._box()
        col = int((canvas.canvasx(px) - m) // cw)
        row = int((canvas.canvasy(py) - m) // ch)
        if col < 0 or row < 0 or col >= self.columns:
            return None
        i = row * self.columns + col
        visible = self._visible()
        return self.cells.get(visible[i]) if i < len(visible) else None

    def _scroll_to(self, key: str) -> None:
        visible = self._visible()
        if key not in visible or not self.columns:
            return
        canvas = self.gallery.canvas
        cw, ch, m, _ = self._box()
        y = m + (visible.index(key) // self.columns) * ch
        total = float(str(canvas.cget("scrollregion")).split()[3]) or 1.0
        top, height = canvas.canvasy(0), canvas.winfo_height()
        if y < top or y + ch > top + height:
            canvas.yview_moveto(max(0.0, y - (height - ch) / 2) / total)

    def _autoscroll(self) -> None:
        """While dragging, scroll when the pointer is near the top or bottom edge."""
        if not self.drag or not self.drag["moving"]:
            return
        canvas = self.gallery.canvas
        y = self.drag["y"] - canvas.winfo_rooty()
        edge = int(50 * self.k)
        if y < edge:
            canvas.yview_scroll(-2, "units")
        elif y > canvas.winfo_height() - edge:
            canvas.yview_scroll(2, "units")
        self._highlight_drop()
        self.root.after(50, self._autoscroll)

    def _blank(self, size: int) -> tk.PhotoImage:
        if size not in self.blanks:
            self.blanks[size] = tk.PhotoImage(width=size, height=size)
        return self.blanks[size]

    def _open_photo(self, name: str) -> None:
        try:
            os.startfile(self.lib.folder / name)  # type: ignore[attr-defined]
        except (OSError, AttributeError):
            pass

    def _reset_order(self) -> None:
        self.lib.reset_order()
        self._regroup()

    # ----------------------------------------------------------------- rename

    def _make_plan(self) -> PlanResult:
        width = max(4, len(str(len(self.keys))))
        return self.lib.plan({k: f"{n:0{width}d}" for n, k in enumerate(self.keys, 1)})

    def _simulate(self) -> None:
        plan = self._make_plan()
        win = tk.Toplevel(self.root)
        win.title("Simulação: nada foi renomeado")
        win.geometry(f"{int(820 * self.k)}x{int(520 * self.k)}")
        info = f"{len(plan.items)} arquivos seriam renomeados."
        if plan.conflicts:
            info += f" {len(plan.conflicts)} ficariam como estão por conflito de nome."
        ttk.Label(win, text=info, padding=6).pack(fill="x")
        tree = ttk.Treeview(win, columns=("de", "para"), show="headings")
        tree.heading("de", text="Nome atual")
        tree.heading("para", text="Novo nome")
        tree.column("de", width=380)
        tree.column("para", width=380)
        bar = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        for item in sorted(plan.items, key=lambda it: it.dst.casefold()):
            tree.insert("", "end", values=(item.src, item.dst))

    def _apply(self) -> None:
        plan = self._make_plan()
        if plan.items:
            msg = f"Renomear {len(plan.items)} arquivos na pasta, na ordem da grade."
        else:
            msg = "Os nomes já estão nessa ordem."
        if plan.conflicts:
            msg += f"\n{len(plan.conflicts)} arquivos ficam com o nome atual por conflito de nome."
        msg += "\nVocê pode desfazer depois."
        dialog = ApplyDialog(self.root, msg, self.lib.first_date())
        if not dialog.ok:
            return
        start = dialog.start
        if not plan.items and start is None:
            return
        keys = list(self.keys)

        def done(count: int) -> str:
            text = f"{count} arquivos renomeados."
            if start is not None:
                exif, file_only = self.lib.dates_written
                text += f" Datas gravadas a partir de {start:%d/%m/%Y %H:%M} em {exif + file_only} fotos"
                text += f" ({file_only} só na data do arquivo)." if file_only else "."
            return text

        self._run_rename(lambda progress: self.lib.apply(plan, order=keys, start=start, progress=progress), done)

    def _undo(self) -> None:
        if self.lib.last_step_is_order():
            self.lib.undo()
            old = self.keys
            self.keys = list(self.lib.propose(rigor_to_threshold(self.rigor.get())).keys)
            if set(self.keys) == set(self.cells):  # same photos: just move them back, keep the scroll
                changed = next((k for k, o in zip(self.keys, old, strict=False) if k != o), None)
                self._layout(force=True)
                if changed:
                    self._scroll_to(changed)
                self._set_busy(False)
            else:
                self._regroup(refresh_status=False)
            self.status_var.set("Última mudança de ordem desfeita.")
            return
        dates = self.lib.last_step_has_dates()
        question = (
            "Desfazer a última aplicação (nomes e datas)?" if dates else "Desfazer a última renomeação dos arquivos?"
        )
        if not messagebox.askyesno("Desfazer", question, parent=self.root):
            return
        self._run_rename(
            lambda progress: self.lib.undo(progress),
            (lambda n: "Nomes e datas da última aplicação desfeitos.") if dates else None,
        )

    def _restore(self) -> None:
        plan = self.lib.restore_plan()
        if not plan.items:
            return
        msg = f"Voltar {len(plan.items)} arquivos ao nome original?\nVocê pode desfazer depois."
        if not messagebox.askyesno("Restaurar nomes originais", msg):
            return
        self._run_rename(lambda progress: self.lib.apply(plan, progress=progress))

    def _run_rename(self, action, done=None) -> None:
        """Run a rename (or undo) in the worker thread; the window stays responsive."""
        self.thumbs.cancel_all()
        self.root.configure(cursor="watch")
        self._renaming = True
        self._set_busy(True)
        self.btn_analyze.state(["disabled"])  # "Parar" does not stop a rename
        self.status_var.set("Gravando nas fotos… não feche a janela.")

        def progress(n, total, text):
            self.events.put(("progress", n, total, text))

        def job() -> None:
            try:
                self.events.put(("rename_done", action(progress), done))
            except OSError as exc:
                self.events.put(("rename_failed", str(exc)))

        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def _after_rename(self, count: int | None, done=None, error: str | None = None) -> None:
        self._renaming = False
        self.root.configure(cursor="")
        self.progress.configure(value=0)
        if error is not None:
            messagebox.showerror(
                "Erro ao gravar",
                f"{error}\nFeche programas que estejam com as fotos abertas e tente de novo.",
            )
            self.lib.recover()
            self.lib.scan()
        self._regroup(refresh_status=False)
        if count is not None:
            self.status_var.set(done(count) if done else f"{count} arquivos renomeados.")
        self._set_busy(False)


def main(folder: str | None = None) -> None:
    if os.name == "nt":
        try:  # sharp text on scaled screens
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    App(root, folder if folder and Path(folder).is_dir() else None)
    root.mainloop()
