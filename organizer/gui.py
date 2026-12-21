"""Tkinter window for the photo organizer (interface in Brazilian Portuguese)."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from .core import DEFAULT_THRESHOLD, InsightFaceDetector, Library, PlanResult, Proposal

THUMB = 150
# Slider 0..100 ("rigor"): higher rigor = smaller distance threshold = more people told apart.
T_MAX, T_MIN = 0.75, 0.35
SELECTED, DROP, IDLE = "#1a73e8", "#f29900", "#ddd"
HINT = (
    "Ordem sugerida: cada foto seguida da mais parecida (pessoas, posição dos rostos e imagem). "
    "Clique para marcar (Ctrl ou Shift para várias) e arraste para outra posição. Duplo clique abre a foto."
)


def rigor_to_threshold(rigor: float) -> float:
    return T_MAX - (T_MAX - T_MIN) * rigor / 100.0


def threshold_to_rigor(threshold: float) -> float:
    return (T_MAX - threshold) * 100.0 / (T_MAX - T_MIN)


class ThumbLoader:
    """Builds thumbnails in a worker thread; Tk images are made on the main thread."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.jobs: queue.Queue = queue.Queue()
        self.done: queue.Queue = queue.Queue()
        self.generation = 0
        threading.Thread(target=self._work, daemon=True).start()
        self._poll()

    def request(self, lib: Library, key: str, marks: list, size: int, callback) -> None:
        self.jobs.put((self.generation, lib, key, list(marks), size, callback))

    def cancel_all(self) -> None:
        self.generation += 1

    def _work(self) -> None:
        while True:
            gen, lib, key, marks, size, callback = self.jobs.get()
            if gen != self.generation:
                continue
            try:
                img = lib.photo_thumbnail(key, marks, size)
            except Exception:
                continue
            self.done.put((gen, img, callback))

    def _poll(self) -> None:
        try:
            while True:
                gen, img, callback = self.done.get_nowait()
                if gen == self.generation:
                    try:
                        callback(ImageTk.PhotoImage(img))
                    except tk.TclError:
                        pass  # widget already destroyed
        except queue.Empty:
            pass
        self.root.after(60, self._poll)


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


class Cell:
    """One photo in the grid: number, thumbnail, file name."""

    def __init__(self, app: "App", key: str):
        self.key = key
        self.frame = tk.Frame(app.gallery.inner, padx=4, pady=4, highlightthickness=3, highlightbackground=IDLE)
        self.number = ttk.Label(self.frame, font=("Segoe UI", 9, "bold"))
        self.number.pack()
        self.pic = tk.Label(self.frame, image=app._blank(app.thumb), bg="#eee", cursor="hand2")
        self.pic.pack()
        name = app.lib.photos[key].original
        short = name if len(name) <= 24 else name[:21] + "…"
        ttk.Label(self.frame, text=short, foreground="#444").pack()
        for w in (self.frame, self.pic, self.number):
            w.cell = self  # lets the drop find the cell under the pointer
            w.bind("<ButtonPress-1>", lambda e: app._press(self, e))
            w.bind("<B1-Motion>", app._motion)
            w.bind("<ButtonRelease-1>", app._release)
            w.bind("<Double-Button-1>", lambda e: app._open_photo(app.lib.photos[self.key].current))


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
        self.images: list[ImageTk.PhotoImage] = []  # keep references alive
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.thumbs = ThumbLoader(root)
        self.blanks: dict[int, tk.PhotoImage] = {}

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
        ttk.Label(self.root, text=HINT, foreground="#555", padding=(8, 0, 8, 6), wraplength=int(1100 * self.k)).pack(
            fill="x"
        )
        self.gallery = ScrollFrame(self.root, padding=(8, 0, 8, 8))
        self.gallery.pack(fill="both", expand=True)
        self.gallery.canvas.bind("<Configure>", lambda e: self._layout(), add="+")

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
            people = {n for m in self.proposal.marks.values() for _, n in m}
            kind = "ajustada por você" if self.proposal.manual else "sugerida"
            self.status_var.set(f"{len(self.keys)} fotos, ordem {kind}; {len(people)} pessoas reconhecidas.")
        self._set_busy(False)

    def _render(self) -> None:
        self.thumbs.cancel_all()
        self.gallery.clear()
        self.images.clear()
        self.cells = {}
        self.columns = 0
        for key in self.keys:
            cell = Cell(self, key)
            self.cells[key] = cell

            def show(photo, label=cell.pic):
                self.images.append(photo)
                label.configure(image=photo)

            self.thumbs.request(self.lib, key, self.proposal.marks.get(key, []), self.thumb, show)
        self._layout(force=True)

    def _layout(self, force: bool = False) -> None:
        """Place cells in reading order; called after a drop or when the window resizes."""
        if not self.cells:
            return
        width = self.gallery.canvas.winfo_width()
        cols = max(1, width // (self.thumb + int(22 * self.k)))
        if cols == self.columns and not force:
            return
        self.columns = cols
        digits = max(4, len(str(len(self.keys))))
        for i, key in enumerate(self.keys):
            cell = self.cells[key]
            cell.frame.grid(row=i // cols, column=i % cols, padx=3, pady=3, sticky="n")
            cell.number.configure(text=f"{i + 1:0{digits}d}")
            cell.frame.configure(highlightbackground=SELECTED if key in self.selected else IDLE)

    # ------------------------------------------------------- select and drag

    def _press(self, cell: Cell, event) -> None:
        ctrl = bool(event.state & 0x0004)
        shift = bool(event.state & 0x0001)
        if shift and self.anchor in self.cells:
            a, b = sorted((self.keys.index(self.anchor), self.keys.index(cell.key)))
            self.selected |= set(self.keys[a : b + 1])
        elif ctrl:
            self.selected ^= {cell.key}
            self.anchor = cell.key
        elif cell.key not in self.selected:
            self.selected = {cell.key}
            self.anchor = cell.key
        self.drag = {"cell": cell, "x": event.x_root, "y": event.y_root, "moving": False, "plain": not (ctrl or shift)}
        self._paint_selection()

    def _motion(self, event) -> None:
        if not self.drag or not self.selected:
            return
        if not self.drag["moving"]:
            if abs(event.x_root - self.drag["x"]) + abs(event.y_root - self.drag["y"]) < 8:
                return
            self.drag["moving"] = True
            self.root.configure(cursor="fleur")
            self._autoscroll()
        self.drag["x"], self.drag["y"] = event.x_root, event.y_root
        self._highlight_drop()

    def _highlight_drop(self) -> None:
        target = self._cell_at(self.drag["x"], self.drag["y"])
        if target is not self.drop_cell:
            if self.drop_cell and self.drop_cell.key in self.cells:
                self.drop_cell.frame.configure(
                    highlightbackground=SELECTED if self.drop_cell.key in self.selected else IDLE
                )
            self.drop_cell = target
            if target:
                target.frame.configure(highlightbackground=DROP)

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
        after = event.x_root > target.frame.winfo_rootx() + target.frame.winfo_width() / 2
        self._move_selected(target.key, after)

    def _move_selected(self, target: str, after: bool) -> None:
        moving = [k for k in self.keys if k in self.selected]
        if target in self.selected:
            self._paint_selection()
            return
        rest = [k for k in self.keys if k not in self.selected]
        at = rest.index(target) + (1 if after else 0)
        self.keys = rest[:at] + moving + rest[at:]
        self.lib.set_order(self.keys)
        self._layout(force=True)
        self.status_var.set(
            f"{len(moving)} foto(s) movidas para a posição {self.keys.index(moving[0]) + 1}. "
            "Clique em Aplicar para renomear os arquivos."
        )
        self._set_busy(False)

    def _paint_selection(self) -> None:
        for key, cell in self.cells.items():
            cell.frame.configure(highlightbackground=SELECTED if key in self.selected else IDLE)

    def _cell_at(self, x: int, y: int) -> Cell | None:
        w = self.root.winfo_containing(x, y)
        while w is not None and not hasattr(w, "cell"):
            w = w.master
        return getattr(w, "cell", None)

    def _autoscroll(self) -> None:
        """While dragging, scroll when the pointer is near the top or bottom edge."""
        if not self.drag or not self.drag["moving"]:
            return
        canvas = self.gallery.canvas
        y = self.drag["y"] - canvas.winfo_rooty()
        edge = int(50 * self.k)
        if y < edge:
            canvas.yview_scroll(-1, "units")
        elif y > canvas.winfo_height() - edge:
            canvas.yview_scroll(1, "units")
        self.root.update_idletasks()
        self._highlight_drop()
        self.root.after(60, self._autoscroll)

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
        if not plan.items:
            messagebox.showinfo("Aplicar", "Nada para renomear: os nomes já estão nessa ordem.")
            return
        msg = f"Renomear {len(plan.items)} arquivos na pasta?\nVocê pode desfazer depois."
        if plan.conflicts:
            msg += f"\n{len(plan.conflicts)} arquivos ficam como estão por conflito de nome."
        if not messagebox.askyesno("Aplicar", msg):
            return
        keys = list(self.keys)
        self._run_rename(lambda: self.lib.apply(plan, order=keys))

    def _undo(self) -> None:
        if self.lib.last_step_is_order():
            self.lib.undo()
            self._regroup(refresh_status=False)
            self.status_var.set("Última mudança de ordem desfeita.")
            return
        self._run_rename(self.lib.undo)

    def _restore(self) -> None:
        plan = self.lib.restore_plan()
        if not plan.items:
            return
        msg = f"Voltar {len(plan.items)} arquivos ao nome original?\nVocê pode desfazer depois."
        if not messagebox.askyesno("Restaurar nomes originais", msg):
            return
        self._run_rename(lambda: self.lib.apply(plan))

    def _run_rename(self, action) -> None:
        self.thumbs.cancel_all()
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            count = action()
        except OSError as exc:
            messagebox.showerror(
                "Erro ao renomear",
                f"{exc}\nFeche programas que estejam com as fotos abertas e tente de novo.",
            )
            self.lib.recover()
            self.lib.scan()
            count = None
        finally:
            self.root.configure(cursor="")
        self._regroup(refresh_status=False)
        if count is not None:
            self.status_var.set(f"{count} arquivos renomeados.")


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
