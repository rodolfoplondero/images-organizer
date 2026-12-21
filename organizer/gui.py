"""Tkinter window for the photo organizer (interface in Brazilian Portuguese)."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from .core import (
    DEFAULT_THRESHOLD,
    NO_FACE,
    OTHERS,
    Assignment,
    Group,
    InsightFaceDetector,
    Library,
    PlanResult,
    sanitize_name,
)

THUMB = 112
PHOTO_THUMB = 150
COLUMNS = 6
# Slider 0..100 ("rigor"): higher rigor = smaller distance threshold = more, smaller groups.
T_MAX, T_MIN = 0.75, 0.35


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

    def request(self, lib: Library, key: str, face: int | None, size: int, callback) -> None:
        self.jobs.put((self.generation, lib, key, face, size, callback))

    def cancel_all(self) -> None:
        self.generation += 1

    def _work(self) -> None:
        while True:
            gen, lib, key, face, size, callback = self.jobs.get()
            if gen != self.generation:
                continue
            try:
                img = lib.face_thumbnail(key, face, size)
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


class App:
    def __init__(self, root: tk.Tk, folder: str | None = None):
        self.root = root
        self.lib: Library | None = None
        self.detector = InsightFaceDetector()
        self.assignment: dict[str, Assignment] = {}
        self.name_vars: dict[str, tk.StringVar] = {}
        self.images: list[ImageTk.PhotoImage] = []  # keep references alive
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.thumbs = ThumbLoader(root)
        self.blanks: dict[int, tk.PhotoImage] = {}

        root.title("Organizar Fotos por Pessoa")
        self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)  # screen scale factor
        self.thumb = int(THUMB * self.k)
        self.photo_thumb = int(PHOTO_THUMB * self.k)
        root.geometry(f"{int(1100 * self.k)}x{int(740 * self.k)}")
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
        self.scale = ttk.Scale(bar, from_=0, to=100, variable=self.rigor, length=220)
        self.scale.pack(side="left")
        self.scale.bind("<ButtonRelease-1>", lambda e: self._regroup())
        ttk.Label(bar, text="separa mais", foreground="#666").pack(side="left", padx=(2, 16))
        self.btn_simulate = ttk.Button(bar, text="Simular", command=self._simulate)
        self.btn_simulate.pack(side="left", padx=2)
        self.btn_apply = ttk.Button(bar, text="Aplicar", command=self._apply)
        self.btn_apply.pack(side="left", padx=2)
        self.btn_undo = ttk.Button(bar, text="Desfazer última ação", command=self._undo)
        self.btn_undo.pack(side="left", padx=(16, 2))
        self.btn_restore = ttk.Button(bar, text="Restaurar nomes originais", command=self._restore)
        self.btn_restore.pack(side="left", padx=2)

        status = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        status.pack(fill="x")
        self.status_var = tk.StringVar(value="Escolha a pasta das fotos e clique em Analisar.")
        ttk.Label(status, textvariable=self.status_var, anchor="w").pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(status, length=220, mode="determinate")
        self.progress.pack(side="right")

        hint = (
            "Dê um nome ao grupo e clique em Aplicar. Mesmo nome em dois grupos = junta os grupos. "
            "Grupos com nome ficam travados quando você mexe no rigor."
        )
        ttk.Label(self.root, text=hint, foreground="#555", padding=(8, 0, 8, 4), wraplength=int(1060 * self.k)).pack(fill="x")
        self.gallery = ScrollFrame(self.root, padding=(8, 0, 8, 8))
        self.gallery.pack(fill="both", expand=True)

    def _set_busy(self, busy: bool) -> None:
        has_lib = self.lib is not None
        ready = has_lib and not busy and bool(self.assignment)
        self.btn_choose.state(["disabled"] if busy else ["!disabled"])
        self.btn_analyze.configure(text="Parar" if busy else "Analisar")
        self.btn_analyze.state(["!disabled"] if has_lib else ["disabled"])
        for b in (self.btn_simulate, self.btn_apply):
            b.state(["!disabled"] if ready else ["disabled"])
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
        self.assignment = {}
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
        parts = [f"{len(lib.photos)} fotos analisadas"]
        if missing:
            parts.append(f"{missing} ainda não analisadas (clique em Analisar para continuar)")
        if lib.duplicates:
            parts.append(f"{len(lib.duplicates)} arquivos repetidos ignorados")
        self.status_var.set(" · ".join(parts) + ".")
        self._set_busy(False)

    # ------------------------------------------------------------------ groups

    def _regroup(self, refresh_status: bool = True) -> None:
        if not self.lib:
            return
        threshold = rigor_to_threshold(self.rigor.get())
        self.assignment = self.lib.propose(threshold)
        self._render_groups()
        if refresh_status:
            groups = sum(1 for g in self.lib.groups(self.assignment) if g.label not in (NO_FACE, OTHERS))
            self.status_var.set(f"{groups} pessoas encontradas (limiar {threshold:.2f}).")
        self._set_busy(False)

    def _render_groups(self) -> None:
        typed = {label: var.get() for label, var in self.name_vars.items()}
        self.thumbs.cancel_all()
        self.gallery.clear()
        self.images.clear()
        self.name_vars = {}
        groups = self.lib.groups(self.assignment)
        for idx, group in enumerate(groups):
            self._group_card(group, idx, typed.get(group.label, ""))

    def _group_card(self, group: Group, idx: int, typed: str) -> None:
        card = ttk.Frame(self.gallery.inner, padding=6, relief="groove")
        card.grid(row=idx // COLUMNS, column=idx % COLUMNS, padx=4, pady=4, sticky="n")
        pic = tk.Label(card, image=self._blank(self.thumb), bg="#ddd")
        pic.pack()
        if group.rep:
            key, face = group.rep
        else:
            key, face = group.keys[0], None

        def show(photo, label=pic):
            self.images.append(photo)
            label.configure(image=photo)

        self.thumbs.request(self.lib, key, face, self.thumb, show)
        title = {NO_FACE: "Sem rosto", OTHERS: "Outros (rostos únicos)"}.get(group.label, group.label)
        ttk.Label(card, text=title, font=("Segoe UI", 9, "bold"), wraplength=self.thumb + 20).pack(pady=(4, 0))
        ttk.Label(card, text=f"{group.count} foto{'s' if group.count != 1 else ''}").pack()
        if group.label not in (NO_FACE, OTHERS):
            var = tk.StringVar(value=typed)
            self.name_vars[group.label] = var
            entry = ttk.Entry(card, textvariable=var, width=16)
            entry.pack(pady=2)
        ttk.Button(card, text="Ver fotos", command=lambda g=group: self._show_photos(g)).pack(pady=(2, 0))

    def _blank(self, size: int) -> tk.PhotoImage:
        if size not in self.blanks:
            self.blanks[size] = tk.PhotoImage(width=size, height=size)
        return self.blanks[size]

    def _show_photos(self, group: Group) -> None:
        win = tk.Toplevel(self.root)
        win.title(f"{group.label} · {group.count} fotos")
        win.geometry("860x600")
        frame = ScrollFrame(win, padding=6)
        frame.pack(fill="both", expand=True)
        refs: list[ImageTk.PhotoImage] = []
        win.refs = refs  # keep images alive with the window
        cols = 5
        for i, key in enumerate(group.keys):
            cell = ttk.Frame(frame.inner, padding=4)
            cell.grid(row=i // cols, column=i % cols, sticky="n")
            pic = tk.Label(cell, image=self._blank(self.photo_thumb), bg="#eee")
            pic.pack()
            ttk.Label(cell, text=self.lib.photos[key].original, wraplength=self.photo_thumb).pack()

            def show(photo, label=pic):
                refs.append(photo)
                label.configure(image=photo)

            self.thumbs.request(self.lib, key, None, self.photo_thumb, show)

    # ----------------------------------------------------------------- rename

    def _names(self) -> dict[str, str]:
        out = {}
        for label, var in self.name_vars.items():
            name = sanitize_name(var.get())
            if name and name != label:
                out[label] = name
        return out

    def _make_plan(self) -> PlanResult | None:
        try:
            return self.lib.plan(self.assignment, self._names())
        except ValueError as exc:
            messagebox.showwarning("Nome inválido", f"{exc}\nEscolha outro nome.")
            return None

    def _simulate(self) -> None:
        plan = self._make_plan()
        if plan is None:
            return
        win = tk.Toplevel(self.root)
        win.title("Simulação: nada foi renomeado")
        win.geometry("820x520")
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
        if plan is None:
            return
        if not plan.items:
            messagebox.showinfo("Aplicar", "Nada para renomear: os nomes já estão assim.")
            return
        msg = f"Renomear {len(plan.items)} arquivos na pasta?\nVocê pode desfazer depois."
        if plan.conflicts:
            msg += f"\n{len(plan.conflicts)} arquivos ficam como estão por conflito de nome."
        if not messagebox.askyesno("Aplicar", msg):
            return
        self._run_rename(lambda: self.lib.apply(plan, self.assignment), clear_names=True)

    def _undo(self) -> None:
        self._run_rename(self.lib.undo, clear_names=True)

    def _restore(self) -> None:
        plan = self.lib.restore_plan()
        if not plan.items:
            return
        msg = f"Voltar {len(plan.items)} arquivos ao nome original?\nVocê pode desfazer depois."
        if not messagebox.askyesno("Restaurar nomes originais", msg):
            return
        self._run_rename(lambda: self.lib.apply(plan), clear_names=True)

    def _run_rename(self, action, clear_names: bool) -> None:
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
        if clear_names:
            self.name_vars = {}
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
