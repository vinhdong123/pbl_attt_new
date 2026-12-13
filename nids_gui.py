#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nids_gui.py — Giao diện phần mềm NIDS (Kali Linux) gồm 3 tab:
  1. "So sanh mo hinh"   : so sánh độ chính xác 5 model baseline (RF, DT, KNN, LogReg, XGB)
                           với mô hình học sâu TabR-lite.
  2. "EDA du lieu"       : phân tích khám phá dataset CIC-IDS2017 (biểu đồ + thống kê).
  3. "Phat hien real-time": khung hiển thị lưu lượng đến theo thời gian thực + cảnh báo.

Cách chạy trên Kali:
    sudo apt install python3-tk        # nếu chưa có Tkinter
    python3 nids_gui.py                # mở giao diện
    python3 nids_gui.py --smoke        # chế độ tự kiểm tra (tự đóng sau 3 giây)

Ghi chú kỹ thuật: nếu matplotlib-TkAgg không nạp được trong môi trường hiện tại
(vd cài lệch Tcl/Tk), chương trình TỰ ĐỘNG chuyển sang vẽ bằng Tk thuần
(tk.Canvas + tk.PhotoImage) nên GUI vẫn chạy được.
"""
from __future__ import annotations

import argparse
import json
import queue as q
import sys
import threading
import time
from pathlib import Path

import numpy as np

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Matplotlib-TkAgg: dùng nếu nạp được, không thì fallback Tk thuần
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    import matplotlib.image as mpimg
    HAS_MPL_TK = True
except Exception:  # noqa: BLE001
    HAS_MPL_TK = False

from realtime_detector import ModelBank, FileTailer, replay_iter  # noqa: E402
from live_sniffer import LiveFlowSniffer, ensure_lab_services, list_interfaces  # noqa: E402

FONT_UI = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
FONT_MONO = "Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono"

BG = "#f4f6f9"
PANEL = "#ffffff"
SURFACE_SOFT = "#f7f9fb"
FG = "#172535"
MUTED = "#566577"
GRIDC = "#e4e9ef"
ACCENT = "#11796b"
ACCENT_HOVER = "#0b6458"
ACCENT_TINT = "#e9f6f1"
SECONDARY = "#7256a1"
SECONDARY_TINT = "#f1edfa"
LOG_SURFACE = "#111d2b"
LOG_TEXT = "#d4dfed"
BAD = "#a73e4d"
ALERT_TINT = "#fceef0"
CARD_GLOW = "#66b5a8"
ALERT_BORDER = "#2a3b51"
ALERT_GLOW = "#f45d63"

ATTACK_COLOR = {"PortScan": "#b45309", "DoS": "#b91c1c", "DDoS": "#991b1b",
                "BruteForce": "#6d28d9"}
EDA_CLASSES = ("BENIGN", "DoS", "DDoS", "PortScan", "BruteForce")
EDA_SPLIT_CHART = "Số flow train và test theo lớp"

MODEL_LABELS = {
    "tabr": "TabR-lite (Deep Learning)",
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "dt": "Decision Tree",
    "knn": "K-Nearest Neighbors",
    "logreg": "Linear Logistic Regression",
}
MODEL_SHORT = {
    "tabr": "TabR-lite\n(DL)",
    "xgb": "XGBoost",
    "rf": "Random\nForest",
    "dt": "Decision\nTree",
    "knn": "KNN",
    "logreg": "Linear\nLogReg",
}
LABEL_TO_KEY = {v: k for k, v in MODEL_LABELS.items()}


# ===========================================================================
# Worker dự đoán chạy trong thread nền
# ===========================================================================
class DetectorWorker(threading.Thread):
    """Đọc flow (live hoặc replay), dự đoán bằng ensemble, đẩy sự kiện vào queue."""

    def __init__(self, models_dir: Path, flow_dir: Path, replay_path: Path | None,
                 threshold: float, show_benign: bool, speed: float,
                 event_q: "q.Queue", stop_event: threading.Event, iface: str | None = None,
                 reset_event: threading.Event | None = None):
        super().__init__(daemon=True)
        self.models_dir, self.flow_dir = models_dir, flow_dir
        self.replay_path, self.threshold = replay_path, threshold
        self.show_benign, self.speed = show_benign, speed
        self.event_q, self.stop_event = event_q, stop_event
        self.iface = iface
        self.reset_event = reset_event

    def run(self):
        try:
            bank = ModelBank(self.models_dir)
        except SystemExit:
            self.event_q.put(("status", "Chua co model — hay chay train.py truoc"))
            return
        warned: set = set()
        n_benign, n_attack = 0, 0
        pending: list[tuple[int, dict]] = []
        t_last = time.time()
        # Cửa sổ trượt 10s theo IP nguồn để nhận diện mẫu hành vi nhiều flow (BruteForce/PortScan/DoS)
        from collections import defaultdict, deque
        win_ports: dict[str, deque] = defaultdict(deque)      # src -> [(ts, dport)]
        win_auth: dict[tuple[str, int], deque] = defaultdict(deque)  # (src, dport) -> [ts]
        win_http: dict[str, deque] = defaultdict(deque)       # src -> [ts]

        def _check_reset(sniffer_obj=None):
            if self.reset_event and self.reset_event.is_set():
                pending.clear()
                win_ports.clear()
                win_auth.clear()
                win_http.clear()
                if sniffer_obj is not None:
                    sniffer_obj.flows.clear()
                self.reset_event.clear()

        def process_pending(force=False):
            """Dự đoán cả lô flow cùng lúc — nhanh hơn nhiều lần so với từng flow."""
            nonlocal n_benign, n_attack, t_last
            _check_reset()
            if not pending:
                return
            if not force and len(pending) < 16 and time.time() - t_last < 0.15:
                return
            take, pending[:] = pending[:512], pending[512:]
            t_last = time.time()
            vecs, valid = [], []
            for row_no, row in take:
                vec = bank._row_to_vec(row, warned)
                if vec is not None:
                    vecs.append(vec)
                    valid.append((row_no, row))
            if not valid:
                return
            import numpy as np
            matrix = np.vstack(vecs)
            labels, confs, _proba, votes = bank.predict_batch(matrix)
            items = []
            now_mono = time.time()
            for i, ((row_no, row), label, conf) in enumerate(zip(valid, labels, confs)):
                detail = " ".join(f"{name}:{vote_l[i][:4]}({vote_c[i]:.2f})"
                                  for name, (vote_l, vote_c) in votes.items())
                n_fwd = int(float(row.get("Total Fwd Packets") or 0))
                n_bwd = int(float(row.get("Total Backward Packets") or 0))
                b_fwd = int(float(row.get("Total Length of Fwd Packets") or 0))
                b_bwd = int(float(row.get("Total Length of Bwd Packets") or 0))
                syn_c = int(float(row.get("SYN Flag Count") or 0))
                pps = float(row.get("Flow Packets/s") or 0)
                pkts = n_fwd + n_bwd
                n_bytes = b_fwd + b_bwd
                ts_now = row.get("Timestamp") or row.get("Flow ID") or time.strftime("%H:%M:%S")
                src_ip = row.get("Source IP") or row.get("SourceIP") or row.get("Src IP") or "-"
                dst_ip = row.get("Destination IP") or row.get("DestIP") or row.get("Dst IP") or "-"
                dport = row.get("Destination Port") or row.get("Dst Port") or "-"
                try:
                    dp_int = int(float(dport))
                except (TypeError, ValueError):
                    dp_int = -1

                # Kết hợp hành vi đa-flow khi chạy live (bỏ qua DNS port 53 và gói phản hồi không có SYN)
                conf_val = float(conf)
                if self.iface and src_ip != "-" and dp_int > 0 and dp_int != 53:
                    if dp_int in (21, 22) and syn_c >= 1:
                        qa = win_auth[(src_ip, dp_int)]
                        qa.append(now_mono)
                        while qa and now_mono - qa[0] > 10.0:
                            qa.popleft()
                        if len(qa) >= 4:
                            label = "BruteForce"
                            conf_val = max(conf_val, 0.88)
                            detail = f"Hybrid(auth={len(qa)}/10s) " + detail
                    elif syn_c >= 1 and dp_int not in (80, 443):
                        qp = win_ports[src_ip]
                        qp.append((now_mono, dp_int))
                        while qp and now_mono - qp[0][0] > 10.0:
                            qp.popleft()
                        if len({p for _, p in qp}) >= 12:
                            label = "PortScan"
                            conf_val = max(conf_val, 0.90)
                            detail = f"Hybrid(ports={len({p for _, p in qp})}/10s) " + detail
                    elif dp_int in (80, 443):
                        qh = win_http[src_ip]
                        qh.append(now_mono)
                        while qh and now_mono - qh[0] > 5.0:
                            qh.popleft()
                        if len(qh) >= 15 and label == "BENIGN":
                            if n_bytes == 0 and syn_c >= 1:
                                label = "DDoS"
                                conf_val = max(conf_val, 0.88)
                                detail = f"Hybrid(syn_flood={len(qh)}/5s) " + detail
                            else:
                                label = "DoS"
                                conf_val = max(conf_val, 0.82)
                                detail = f"Hybrid(http={len(qh)}/5s) " + detail

                is_attack = label != "BENIGN"
                n_attack += int(is_attack)
                n_benign += int(not is_attack)
                item = {
                    "time": ts_now,
                    "src": src_ip,
                    "dst": dst_ip,
                    "port": dport,
                    "pkts": f"{pkts:,}",
                    "bytes": f"{n_bytes:,}",
                    "label": label, "conf": conf_val, "detail": detail,
                    "display": True,
                    "alert": None,
                    "banner": None,
                }
                if is_attack and conf_val >= self.threshold:
                    ev = f"pkts={pkts}, bytes={n_bytes}B, SYN={syn_c}, rate={pps:.0f} pkt/s"
                    item["banner"] = f"[!] CẢNH BÁO {label} lúc {ts_now} | {src_ip} -> {dst_ip}:{dport} ({ev})"
                    item["alert"] = (
                        f"[{ts_now}] PHÁT HIỆN {label} (conf={conf_val:.2f}) | {src_ip} -> {dst_ip}:{dport}\n"
                        f"    Bằng chứng: {ev} | Model: {detail}"
                    )
                items.append(item)
            if items:
                self.event_q.put(("batch", items))

        try:
            if self.iface:
                self.event_q.put(("status", f"Đang bắt gói live trên '{self.iface}' ..."))
                sniffer = LiveFlowSniffer(iface=self.iface)
                for rows in sniffer.stream_flows(self.stop_event):
                    if self.stop_event.is_set():
                        break
                    _check_reset(sniffer)
                    for row in rows:
                        pending.append((0, row))
                    process_pending(force=True)
            elif self.replay_path:
                self.event_q.put(("status", f"Phat lai {self.replay_path.name} ..."))
                for row_no, row in replay_iter(self.replay_path):
                    if self.stop_event.is_set():
                        break
                    pending.append((row_no, row))
                    process_pending()
                    if self.speed:
                        time.sleep(1.0 / self.speed)
            else:
                self.event_q.put(("status", f"Doi file CSV trong {self.flow_dir} ..."))
                tails: dict[Path, FileTailer] = {}
                while not self.stop_event.is_set():
                    try:
                        current = {p for p in self.flow_dir.glob("*.csv") if p.stat().st_size > 0}
                    except OSError:
                        current = set()
                    for p in current:
                        if p not in tails:
                            tails[p] = FileTailer(p)
                    for p in list(tails):
                        if p not in current:
                            tails.pop(p)
                            continue
                        for row in tails[p].poll():
                            pending.append((0, row))
                    process_pending()
                    time.sleep(1.0)
        except Exception as e:  # noqa: BLE001
            self.event_q.put(("status", f"Loi worker: {e}"))
        process_pending(force=True)
        self.event_q.put(("done", f"Tam dung. benign={n_benign:,} attack={n_attack:,}"))


# ===========================================================================
# Ứng dụng chính
# ===========================================================================
class App(tk.Tk):
    def __init__(self, smoke: bool = False):
        super().__init__()
        self.title("NIDS-Kali")
        screen_width, screen_height = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(1380, max(960, screen_width - 64))
        height = min(860, max(690, screen_height - 84))
        self.geometry(f"{width}x{height}+{max(0, (screen_width - width) // 2)}+16")
        self.minsize(960, 690)
        self.configure(bg=BG)
        self._setup_style()
        self.event_q: "q.Queue" = q.Queue(maxsize=4000)
        self.stop_event = threading.Event()
        self.reset_event = threading.Event()
        self.worker = None
        self.counts: dict[str, int] = {}
        self.n_benign, self.n_attack = 0, 0
        self._photo_cm = None   # tham chiếu PhotoImage confusion matrix (tab 1)
        self._photo_eda = None  # tham chiếu PhotoImage biểu đồ EDA (tab 2)

        self._build_overview()
        self.note = ttk.Notebook(self)
        self.note.pack(fill="both", expand=True, padx=22, pady=(0, 8))
        self.tab1 = ttk.Frame(self.note)
        self.tab2 = ttk.Frame(self.note)
        self.tab3 = ttk.Frame(self.note)
        self.note.add(self.tab1, text="So sánh mô hình")
        self.note.add(self.tab2, text="Khám phá dữ liệu")
        self.note.add(self.tab3, text="Phát hiện Real-time")
        self.note.enable_traversal()

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()

        self.status = tk.StringVar(value="Sẵn sàng")
        tk.Label(self, textvariable=self.status, anchor="w", bg=BG, fg=MUTED,
                 font=(FONT_UI, 9)).pack(fill="x", padx=22, pady=(0, 8))

        self.after(150, self._poll_events)
        self._refresh_tab1()
        self._refresh_tab2()
        if not HAS_MPL_TK:
            self.set_status("Chu y: matplotlib-TkAgg khong nap duoc — GUI tu dong dung Tk thuan "
                            "(pip install matplotlib de co bieu do dep hon)")
        if smoke:
            self.after(3000, self._smoke_done)

    def _build_overview(self):
        heading = tk.Frame(self, bg=PANEL)
        heading.pack(fill="x")
        heading.columnconfigure(0, weight=1)
        title = tk.Frame(heading, bg=PANEL)
        title.grid(row=0, column=0, sticky="w", padx=(22, 12), pady=5)
        tk.Label(title, text="NIDS-Kali", bg=PANEL, fg=FG,
                 font=(FONT_UI, 17, "bold")).pack(side="left")
        tk.Label(title, text="Phát hiện tấn công mạng", bg=PANEL, fg=MUTED,
                 font=(FONT_UI, 9)).pack(side="left", padx=(12, 0))
        dataset = tk.Frame(heading, bg=PANEL)
        dataset.grid(row=0, column=1, sticky="e", padx=(0, 22))
        tk.Label(dataset, text="CIC-IDS2017", bg=PANEL, fg=ACCENT,
                 font=(FONT_UI, 10, "bold")).pack(side="left")
        self.dataset_classes = tk.Label(dataset, bg=PANEL, fg=MUTED, font=(FONT_UI, 9))
        self.dataset_classes.pack(side="left", padx=(10, 0))

        glow = tk.Canvas(heading, bg=PANEL, height=2, borderwidth=0, highlightthickness=0)
        glow.grid(row=1, column=0, columnspan=2, sticky="ew")

        def draw_glow(event):
            glow.delete("all")
            start, end = (42, 156, 134), (213, 235, 229)
            segments = 36
            for i in range(segments):
                t = i / (segments - 1)
                rgb = tuple(round(a + (b - a) * t) for a, b in zip(start, end))
                glow.create_rectangle(i * event.width / segments, 0, (i + 1) * event.width / segments, 2,
                                      fill="#%02x%02x%02x" % rgb, outline="")

        glow.bind("<Configure>", draw_glow)

        overview = ttk.Frame(self, style="Dashboard.TFrame")
        overview.pack(fill="x", padx=22, pady=7)
        self.overview_values = {}
        self.overview_best_model = tk.StringVar(value="Accuracy cao nhất")
        cards = (
            ("flows", "Flow trong dữ liệu gốc", None, FG),
            ("test", "Flow trên tập kiểm tra", None, FG),
            ("best", None, self.overview_best_model, ACCENT),
            ("tabr", "TabR-lite • Accuracy", None, SECONDARY),
        )
        for col, (name, title_text, title_var, color) in enumerate(cards):
            column = 2 * col
            overview.columnconfigure(column, weight=1, uniform="overview")
            if col:
                tk.Frame(overview, bg=GRIDC, width=1).grid(row=0, column=column - 1, sticky="ns", pady=9)
            card = tk.Frame(overview, bg=PANEL, highlightthickness=1, highlightbackground=PANEL)
            card.grid(row=0, column=column, sticky="nsew", padx=4, pady=3)
            label_options = {"textvariable": title_var} if title_var else {"text": title_text}
            caption = tk.Label(card, **label_options, bg=PANEL, fg=MUTED, anchor="w", font=(FONT_UI, 9))
            caption.pack(fill="x", padx=11, pady=(3, 0))
            value = tk.Label(card, text="—", bg=PANEL, fg=color,
                             font=(FONT_UI, 16, "bold"), anchor="w")
            value.pack(fill="x", padx=11, pady=(0, 4))
            self.overview_values[name] = value

            for widget in (card, caption, value):
                widget.bind("<Enter>", lambda event, target=card: target.configure(highlightbackground=CARD_GLOW))
            card.bind("<Leave>", lambda event, target=card: target.after_idle(self._reset_card_border, target))

    def _reset_card_border(self, card):
        x, y = card.winfo_pointerxy()
        left, top = card.winfo_rootx(), card.winfo_rooty()
        if not (left <= x < left + card.winfo_width() and top <= y < top + card.winfo_height()):
            card.configure(highlightbackground=PANEL)

    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        self.option_add("*Font", (FONT_UI, 9))
        style.configure("Dashboard.TFrame", background=PANEL, padding=4,
                        borderwidth=1, relief="solid", bordercolor=GRIDC,
                        lightcolor=GRIDC, darkcolor=GRIDC)
        style.configure("TFrame", background=BG)
        style.configure("TNotebook", background=BG, borderwidth=0, bordercolor=GRIDC,
                        tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, borderwidth=0,
                        bordercolor=GRIDC, padding=(17, 7), font=(FONT_UI, 10, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", ACCENT_TINT), ("active", SURFACE_SOFT)],
                  foreground=[("selected", ACCENT), ("active", FG)],
                  bordercolor=[("selected", ACCENT_TINT)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG,
                        rowheight=29, borderwidth=1, bordercolor=GRIDC, relief="flat", font=(FONT_UI, 10))
        style.configure("Treeview.Heading", background=SURFACE_SOFT, foreground=FG,
                        bordercolor=GRIDC, relief="flat", font=(FONT_UI, 9, "bold"))
        style.map("Treeview.Heading", background=[("active", ACCENT_TINT)])
        style.map("Treeview", background=[("selected", ACCENT_TINT)],
                  foreground=[("selected", FG)])
        style.configure("TButton", background=PANEL, foreground=ACCENT, bordercolor=GRIDC,
                        padding=(10, 5), relief="flat", font=(FONT_UI, 9, "bold"))
        style.map("TButton", background=[("disabled", "#e6eef6"), ("active", ACCENT_TINT)],
                  foreground=[("disabled", "#586a80")])
        style.configure("Primary.TButton", background=ACCENT, foreground=PANEL, bordercolor=ACCENT)
        style.map("Primary.TButton", background=[("disabled", "#e6eef6"), ("active", ACCENT_HOVER)],
                  foreground=[("disabled", "#586a80"), ("!disabled", PANEL)])
        style.configure("Toolbar.TButton", width=0, padding=(6, 4))
        style.configure("Toolbar.Primary.TButton", width=0, padding=(7, 4))
        style.configure("TCheckbutton", background=BG, foreground=FG, font=(FONT_UI, 9))
        style.configure("Toolbar.TCheckbutton", background=PANEL, foreground=FG)
        style.map("Toolbar.TCheckbutton", background=[("active", PANEL)])
        style.configure("TCombobox", fieldbackground=PANEL, background=ACCENT_TINT,
                        foreground=FG, arrowcolor=FG)

        style.configure("Live.Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG,
                        rowheight=27, borderwidth=1, bordercolor="#a8a8a8", relief="solid", font=(FONT_UI, 9))
        style.configure("Live.Treeview.Heading", background=SURFACE_SOFT, foreground=FG,
                        relief="flat", font=(FONT_UI, 9, "bold"))
        style.map("Live.Treeview.Heading", background=[("active", ACCENT_TINT)])
        style.map("Live.Treeview", background=[("selected", ACCENT_TINT)],
                  foreground=[("selected", FG)])

    def _smoke_done(self):
        print("GUI SMOKE OK (HAS_MPL_TK=%s)" % HAS_MPL_TK)
        self.destroy()

    def set_status(self, text: str):
        self.status.set(text)

    # ------------------------------------------------------------------ TAB 1
    def _build_tab1(self):
        f = self.tab1
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", padx=10, pady=6)
        tk.Label(top, text="Đánh giá mô hình", bg=BG, fg=FG,
                 font=(FONT_UI, 16, "bold")).pack(side="left")
        ttk.Button(top, text="Cập nhật", command=self._refresh_tab1).pack(side="right")

        body = tk.Frame(f, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        body.columnconfigure(0, weight=11, uniform="evaluation")
        body.columnconfigure(1, weight=10, uniform="evaluation")
        body.rowconfigure(0, weight=1)

        comparison = ttk.Frame(body, style="Dashboard.TFrame")
        comparison.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(comparison, text="Accuracy và Macro-F1", bg=PANEL, fg=FG,
                 font=(FONT_UI, 13, "bold")).pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(comparison, text="So sánh trên tập kiểm tra CIC-IDS2017", bg=PANEL, fg=MUTED,
                 font=(FONT_UI, 9)).pack(anchor="w", padx=14, pady=(1, 5))
        if HAS_MPL_TK:
            self.fig_cmp = Figure(figsize=(4.5, 3.0), dpi=100, facecolor=PANEL, layout="constrained")
            self.ax_cmp = self.fig_cmp.add_subplot(111)
            self.canvas_cmp = FigureCanvasTkAgg(self.fig_cmp, master=comparison)
            self.canvas_cmp.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(2, 9))
            self.canvas_cmp.mpl_connect("motion_notify_event", self._update_comparison_tooltip)
            for event_name in ("figure_leave_event", "resize_event"):
                self.canvas_cmp.mpl_connect(event_name, lambda _event: self._update_comparison_tooltip())
        else:
            self.canvas_bar = tk.Canvas(comparison, width=390, height=290, bg=PANEL,
                                        highlightthickness=0)
            self.canvas_bar.pack(fill="both", expand=True, padx=10, pady=(2, 9))
            self._comparison_plot = None
            self.canvas_bar.bind("<Configure>", self._redraw_comparison_fallback)

        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        metrics_panel = ttk.Frame(right, style="Dashboard.TFrame")
        metrics_panel.pack(fill="x")
        tk.Label(metrics_panel, text="Kết quả từng mô hình", bg=PANEL, fg=FG,
                 font=(FONT_UI, 13, "bold")).pack(anchor="w", padx=12, pady=(9, 6))
        cols = ("model", "accuracy", "macro_f1", "weighted_f1")
        self.tree_metrics = ttk.Treeview(metrics_panel, columns=cols, show="headings", height=6)
        for cid, txt, w, anc in zip(
            cols,
            ("Mô hình", "Accuracy", "Macro-F1", "Weighted-F1"),
            (151, 70, 70, 80),
            ("w", "center", "center", "center"),
        ):
            self.tree_metrics.heading(cid, text=txt)
            self.tree_metrics.column(cid, width=w, minwidth=62, anchor=anc)
        self.tree_metrics.tag_configure("best_row", background=ACCENT_TINT, foreground=ACCENT,
                                        font=(FONT_UI, 9, "bold"))
        self.tree_metrics.tag_configure("tabr_row", background=SECONDARY_TINT, foreground=SECONDARY,
                                        font=(FONT_UI, 9, "bold"))
        self.tree_metrics.tag_configure("alternate", background="#f7faff")
        self.tree_metrics.pack(fill="x", padx=12, pady=(0, 9))

        matrix = ttk.Frame(right, style="Dashboard.TFrame")
        matrix.pack(fill="both", expand=True, pady=(9, 0))
        sel = tk.Frame(matrix, bg=PANEL)
        sel.pack(fill="x", padx=12, pady=(8, 3))
        tk.Label(sel, text="Ma trận nhầm lẫn", bg=PANEL, fg=FG,
                 font=(FONT_UI, 11, "bold")).pack(side="left")
        self.btn_zoom_matrix = ttk.Button(sel, text="Xem lớn", style="Toolbar.TButton",
                                          command=self._open_confusion_image, state="disabled")
        self.btn_zoom_matrix.pack(side="right")
        self.cmb_model = ttk.Combobox(sel, state="readonly", width=20)
        self.cmb_model.pack(side="right", padx=6)
        self.matrix_window = None
        self.cmb_model.bind("<<ComboboxSelected>>", lambda _e: self._show_confusion())

        if HAS_MPL_TK:
            self.fig_cm = Figure(figsize=(3.5, 2.0), dpi=100, facecolor=PANEL)
            self.ax_cm = self.fig_cm.add_axes((0, 0, 1, 1))
            self.canvas_cm = FigureCanvasTkAgg(self.fig_cm, master=matrix)
            self.canvas_cm.get_tk_widget().pack(fill="both", expand=True, padx=5)
        else:
            self.lbl_cm = tk.Label(matrix, bg=PANEL)
            self.lbl_cm.pack(fill="both", expand=True)

    def _refresh_tab1(self):
        if HAS_MPL_TK:
            self._comparison_tooltip = None
            self._comparison_hover = None
        metrics_path = ROOT / "reports" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        self.overview_values["best"].configure(text="—")
        self.overview_best_model.set("Accuracy cao nhất")
        self.overview_values["tabr"].configure(text="—")
        if not metrics:
            msg = "Chua co ket qua train.\nChay:  python3 train.py"
            if HAS_MPL_TK:
                self.ax_cmp.clear()
                self.ax_cmp.text(0.5, 0.5, msg, ha="center", va="center", color=FG, fontsize=12)
                self.ax_cmp.axis("off")
                self.canvas_cmp.draw_idle()
            else:
                self._comparison_plot = None
                self._redraw_comparison_fallback()
            self.tree_metrics.delete(*self.tree_metrics.get_children())
            self.cmb_model["values"] = []
            self.cmb_model.set("")
            self._show_confusion()
            return

        names = sorted(metrics, key=lambda name: metrics[name]["accuracy"], reverse=True)
        best = names[0]
        self.overview_values["best"].configure(text=f"{metrics[best]['accuracy']:.2%}".replace(".", ","))
        self.overview_best_model.set(f"{MODEL_LABELS.get(best, best)} • Accuracy cao nhất")
        if "tabr" in metrics:
            self.overview_values["tabr"].configure(text=f"{metrics['tabr']['accuracy']:.2%}".replace(".", ","))
        acc = [metrics[n]["accuracy"] * 100.0 for n in names]
        mf1 = [metrics[n]["macro_f1"] * 100.0 for n in names]
        short_labels = [MODEL_SHORT.get(n, n) for n in names]
        full_labels = [MODEL_LABELS.get(n, n) for n in names]

        if HAS_MPL_TK:
            self.ax_cmp.clear()
            self.ax_cmp.set_facecolor(PANEL)
            positions = np.arange(len(names))
            self.ax_cmp.axhspan(-0.42, 0.42, color=ACCENT_TINT, linewidth=0, zorder=0)
            if "tabr" in names and best != "tabr":
                tabr_row = names.index("tabr")
                self.ax_cmp.axhspan(tabr_row - 0.42, tabr_row + 0.42, color=SECONDARY_TINT, linewidth=0, zorder=0)
            self.ax_cmp.scatter(acc, positions - 0.12, color=ACCENT, s=48, label="Accuracy", zorder=3)
            self.ax_cmp.scatter(mf1, positions + 0.12, color=SECONDARY, marker="D", s=34, label="Macro-F1", zorder=3)
            self.ax_cmp.set_yticks(positions, [label.replace("\n", " ") for label in short_labels])
            self.ax_cmp.invert_yaxis()
            lower = max(0, min(98, int(min(acc + mf1))))
            self.ax_cmp.set_xlim(lower, 100 + max(0.08, (100 - lower) * 0.03))
            self.ax_cmp.set_xlabel("Điểm trên tập test (%)", color=MUTED, labelpad=8)
            self.ax_cmp.grid(axis="x", color=GRIDC, linestyle="--")
            self.ax_cmp.legend(frameon=False, labelcolor=FG, fontsize=9, ncol=2,
                               loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0)
            self.ax_cmp.tick_params(colors=MUTED, labelsize=9, length=0)
            for side in ("top", "right", "left"):
                self.ax_cmp.spines[side].set_visible(False)
            self.ax_cmp.spines["bottom"].set_color(GRIDC)
            self._comparison_points = [
                (score, position + offset, model, metric, color)
                for values, offset, metric, color in (
                    (acc, -0.12, "Accuracy", ACCENT), (mf1, 0.12, "Macro-F1", SECONDARY),
                )
                for score, position, model in zip(values, positions, full_labels)
            ]
            tooltip = self.ax_cmp.annotate(
                "", (0, 0), xytext=(10, 10), textcoords="offset points",
                fontsize=9, color=FG, bbox=dict(boxstyle="round,pad=0.45", fc=PANEL, ec=GRIDC),
                zorder=5,
            )
            tooltip.set_in_layout(False)
            tooltip.set_visible(False)
            self._comparison_tooltip = tooltip
            self.canvas_cmp.draw_idle()
        else:
            self._comparison_plot = (short_labels, {"Accuracy": [a / 100 for a in acc],
                                                     "Macro-F1": [m / 100 for m in mf1]})
            self._redraw_comparison_fallback()

        self.tree_metrics.delete(*self.tree_metrics.get_children())
        for i, (n, full) in enumerate(zip(names, full_labels)):
            if n == best:
                tags = ("best_row",)
            elif n == "tabr":
                tags = ("tabr_row",)
            else:
                tags = ("alternate",) if i % 2 else ()
            self.tree_metrics.insert("", "end", values=(
                full,
                f"{metrics[n]['accuracy']*100:.2f}%",
                f"{metrics[n]['macro_f1']*100:.2f}%",
                f"{metrics[n]['weighted_f1']*100:.2f}%",
            ), tags=tags)
        self.cmb_model["values"] = full_labels
        if full_labels:
            self.cmb_model.current(0)
            self._show_confusion()

    def _update_comparison_tooltip(self, event=None):
        tooltip = getattr(self, "_comparison_tooltip", None)
        if tooltip is None:
            return

        selected = None
        if event is not None and event.inaxes is self.ax_cmp:
            positions = self.ax_cmp.transData.transform([(x, y) for x, y, *_ in self._comparison_points])
            distances = np.hypot(positions[:, 0] - event.x, positions[:, 1] - event.y)
            nearest = int(distances.argmin())
            if distances[nearest] <= self.fig_cmp.dpi * 7 / 72:
                selected = nearest

        if selected == self._comparison_hover:
            return
        self._comparison_hover = selected
        tooltip.set_visible(selected is not None)
        if selected is not None:
            score, y, model, metric, color = self._comparison_points[selected]
            bounds = self.fig_cmp.bbox
            left = event.x >= bounds.x0 + bounds.width / 2
            below = event.y >= bounds.y0 + bounds.height / 2
            tooltip.xy = (score, y)
            tooltip.set_position((-11 if left else 11, -10 if below else 10))
            tooltip.set_horizontalalignment("right" if left else "left")
            tooltip.set_verticalalignment("top" if below else "bottom")
            percentage = f"{score:.4f}%".replace(".", ",")
            tooltip.set_text(f"{model}\n{metric}  {percentage}")
            tooltip.get_bbox_patch().set_edgecolor(color)

            extent = tooltip.get_window_extent(self.canvas_cmp.get_renderer())
            scale = self.fig_cmp.dpi / 72
            margin = 6 * scale
            dx = max(0, bounds.x0 + margin - extent.x0) - max(0, extent.x1 - bounds.x1 + margin)
            dy = max(0, bounds.y0 + margin - extent.y0) - max(0, extent.y1 - bounds.y1 + margin)
            x_offset, y_offset = tooltip.get_position()
            tooltip.set_position((x_offset + dx / scale, y_offset + dy / scale))
        self.canvas_cmp.draw_idle()

    def _redraw_comparison_fallback(self, _event=None):
        if self._comparison_plot:
            names, scores = self._comparison_plot
            self._draw_bar_tk(self.canvas_bar, names, scores, title="Điểm trên tập kiểm tra (%)")
        else:
            self.canvas_bar.delete("all")
            self.canvas_bar.create_text(self.canvas_bar.winfo_width() / 2, self.canvas_bar.winfo_height() / 2,
                                        text="Chưa có kết quả huấn luyện", fill=MUTED)

    def _draw_bar_tk(self, canvas: tk.Canvas, names: list[str],
                     series: dict[str, list[float]], title: str = ""):
        """Vẽ biểu đồ cột nhóm bằng Tk thuần (fallback khi không có matplotlib)."""
        canvas.delete("all")
        w, h = max(canvas.winfo_width(), 400), max(canvas.winfo_height(), 300)
        n_series = len(series)
        group_w = (w - 90) / max(len(names), 1)
        bar_w = min(26, (group_w - 8) / max(n_series, 1))
        colors = [ACCENT, SECONDARY]
        canvas.create_text(w // 2, 18, text=title, fill=FG, font=("TkDefaultFont", 11, "bold"))
        # trục + lưới
        x0, y0, x1, y1 = 70, 50, w - 20, h - 55
        for frac in (0.25, 0.5, 0.75, 1.0):
            yy = y1 - (y1 - y0) * frac
            canvas.create_line(x0, yy, x1, yy, fill=GRIDC, dash=(2, 3))
            canvas.create_text(x0 - 6, yy, text=f"{frac:.0%}", fill="#9fb2c8",
                               font=("TkDefaultFont", 7), anchor="e")
        canvas.create_line(x0, y0 - 6, x0, y1, fill=GRIDC)
        canvas.create_line(x0, y1, x1, y1, fill=GRIDC)
        for i, name in enumerate(names):
            gx = x0 + i * group_w + 6
            for s_idx, (s_name, vals) in enumerate(series.items()):
                v = min(max(vals[i], 0), 1)
                bh = (y1 - y0) * v
                bx = gx + s_idx * bar_w
                canvas.create_rectangle(bx, y1 - bh, bx + bar_w, y1,
                                        fill=colors[s_idx % len(colors)], outline="")
                canvas.create_text(bx + bar_w / 2, y1 - bh - 6, text=f"{v:.3f}", fill=FG,
                                   font=("TkDefaultFont", 7))
            canvas.create_text(gx + (bar_w * n_series) / 2, y1 + 14, text=name, fill=FG,
                               font=("TkDefaultFont", 9))
        for s_idx, s_name in enumerate(series):
            lx = x0 + s_idx * 110
            canvas.create_rectangle(lx, h - 32, lx + 10, h - 24,
                                    fill=colors[s_idx % len(colors)], outline="")
            canvas.create_text(lx + 14, h - 28, text=s_name, fill=FG, font=("TkDefaultFont", 8),
                               anchor="w")

    def _confusion_path(self):
        model = self.cmb_model.get()
        key = LABEL_TO_KEY.get(model, model)
        return ROOT / "reports" / f"confusion_{key}.png"

    def _show_confusion(self):
        model = self.cmb_model.get()
        png = self._confusion_path()
        has_image = bool(model) and png.is_file()
        self.btn_zoom_matrix.configure(state="normal" if has_image else "disabled")
        image = None
        if HAS_MPL_TK:
            if has_image:
                image = mpimg.imread(png)
            self._draw_confusion_image(self.ax_cm, self.canvas_cm, image)
        else:
            if has_image:
                image = tk.PhotoImage(master=self, file=str(png))
            self._photo_cm = image
            self.lbl_cm.configure(image=image or "", text="" if has_image else "Chưa có ma trận nhầm lẫn",
                                  fg=MUTED)

        popup = self.matrix_window
        if popup is None or not popup.winfo_exists():
            return
        self.matrix_preview_title.configure(text=model)
        if HAS_MPL_TK:
            self._draw_confusion_image(self.matrix_preview_axes, self.matrix_preview_canvas, image)
        else:
            preview = self.matrix_preview_label
            preview.image = None
            if has_image:
                size = self.matrix_preview_size
                factor = max(1, (max(image.width(), image.height()) + size - 1) // size)
                preview.image = image.subsample(factor)
            preview.configure(image=preview.image or "", text="" if has_image else "Chưa có ma trận nhầm lẫn")

    @staticmethod
    def _draw_confusion_image(axes, canvas, image):
        axes.clear()
        if image is None:
            axes.text(0.5, 0.5, "Chưa có ma trận nhầm lẫn", ha="center", va="center", color=MUTED)
        else:
            axes.imshow(image)
        axes.axis("off")
        canvas.draw_idle()

    def _open_confusion_image(self):
        if not self._confusion_path().is_file():
            return
        if self.matrix_window is not None and self.matrix_window.winfo_exists():
            self.matrix_window.lift()
            return
        popup = self.matrix_window = tk.Toplevel(self, bg=PANEL)
        popup.title("Ma trận nhầm lẫn")
        popup.transient(self)
        side = min(760, self.winfo_screenwidth() - 80, self.winfo_screenheight() - 90)
        popup.geometry(f"{side}x{side}")
        popup.bind("<Escape>", lambda _event: popup.destroy())
        self.matrix_preview_title = tk.Label(popup, bg=PANEL, fg=FG, font=(FONT_UI, 15, "bold"))
        self.matrix_preview_title.pack(pady=(12, 2))

        if HAS_MPL_TK:
            figure = Figure(facecolor=PANEL, dpi=100)
            self.matrix_preview_axes = figure.add_axes((0.02, 0.02, 0.96, 0.96))
            self.matrix_preview_canvas = FigureCanvasTkAgg(figure, master=popup)
            self.matrix_preview_canvas.get_tk_widget().pack(fill="both", expand=True)
        else:
            self.matrix_preview_size = max(1, side - 75)
            self.matrix_preview_label = tk.Label(popup, bg=PANEL, fg=MUTED)
            self.matrix_preview_label.pack(fill="both", expand=True)
        self._show_confusion()

    # ------------------------------------------------------------------ TAB 2
    def _build_tab2(self):
        f = self.tab2
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", padx=10, pady=6)
        tk.Label(top, text="Phân tích dữ liệu CIC-IDS2017", bg=BG, fg=FG,
                 font=(FONT_UI, 16, "bold")).pack(side="left")
        ttk.Button(top, text="Chạy phân tích EDA", command=self._run_eda).pack(side="right", padx=4)
        ttk.Button(top, text="Làm mới", command=self._refresh_tab2).pack(side="right", padx=4)

        body = tk.Frame(f, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)
        right = ttk.Frame(body, width=458, style="Dashboard.TFrame")
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
        tk.Label(right, text="Thống kê tổng hợp", bg=PANEL, fg=FG,
                 font=(FONT_UI, 13, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
        self.eda_updated = tk.Label(right, bg=PANEL, fg=MUTED, font=(FONT_UI, 9))
        self.eda_updated.pack(anchor="w", padx=16, pady=(1, 12))

        metrics = tk.Frame(right, bg=ACCENT_TINT)
        metrics.pack(fill="x", padx=16, pady=(0, 10))
        self.eda_values = []
        for col, title in enumerate(("Tổng số flow", "Tệp CSV", "Flow trong mẫu")):
            metrics.columnconfigure(col, weight=1, uniform="eda")
            tk.Label(metrics, text=title, bg=ACCENT_TINT, fg=MUTED,
                     font=(FONT_UI, 9)).grid(row=0, column=col, sticky="w", padx=10, pady=(8, 0))
            value = tk.Label(metrics, bg=ACCENT_TINT, fg=FG, font=(FONT_UI, 14, "bold"))
            value.grid(row=1, column=col, sticky="w", padx=10, pady=(0, 8))
            self.eda_values.append(value)

        stats = tk.Frame(right, bg=PANEL)
        stats.pack(fill="both", expand=True, padx=(16, 7), pady=(0, 10))
        scrollbar = ttk.Scrollbar(stats)
        scrollbar.pack(side="right", fill="y")
        self.txt_eda = tk.Text(stats, bg=PANEL, fg=FG, font=(FONT_UI, 9),
                               relief="flat", borderwidth=0, highlightthickness=0, padx=0,
                               wrap="word", spacing1=2, spacing3=2, yscrollcommand=scrollbar.set)
        self.txt_eda.pack(fill="both", expand=True, padx=(0, 8))
        scrollbar.configure(command=self.txt_eda.yview)

        def resize_stats(event):
            end = max(1, event.width - 4)
            self.txt_eda.configure(tabs=(end, "right"))
            self.txt_eda.tag_configure("split_row", tabs=(int(end * 0.63), "right", end, "right"))

        self.txt_eda.bind("<Configure>", resize_stats)
        self.txt_eda.tag_configure("section", font=(FONT_UI, 10, "bold"),
                                   spacing1=10, spacing3=5)
        self.txt_eda.tag_configure("value", font=(FONT_MONO, 9), foreground=FG)
        self.txt_eda.tag_configure("detail", foreground=MUTED, spacing3=6)
        self.txt_eda.tag_configure("split_header", font=(FONT_UI, 9, "bold"), foreground=MUTED)

        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="Biểu đồ", bg=BG, fg=FG).pack(anchor="w")
        self.eda_chart_name = tk.StringVar(self)
        self.eda_chart_picker = ttk.Menubutton(
            left, textvariable=self.eda_chart_name, direction="below", width=38, takefocus=True)
        self.eda_chart_menu = tk.Menu(self.eda_chart_picker, tearoff=False)
        self.eda_chart_picker.configure(menu=self.eda_chart_menu)
        self.eda_chart_picker.pack(anchor="w", pady=2)

        charts = ttk.Frame(left, style="Dashboard.TFrame")
        charts.pack(fill="both", expand=True, pady=(8, 0))
        charts.columnconfigure(0, weight=1)
        charts.rowconfigure(0, weight=1)
        if HAS_MPL_TK:
            self.fig_eda = Figure(figsize=(7.4, 5.2), dpi=100, facecolor=PANEL)
            self.ax_eda = self.fig_eda.add_subplot(111)
            self.canvas_eda = FigureCanvasTkAgg(self.fig_eda, master=charts)
            self.eda_image_view = self.canvas_eda.get_tk_widget()
        else:
            self.lbl_eda = tk.Label(charts, bg=PANEL)
            self.eda_image_view = self.lbl_eda
        self.eda_image_view.grid(row=0, column=0, sticky="nsew")
        self.eda_split_canvas = tk.Canvas(charts, bg=PANEL, width=1, height=1,
                                          highlightthickness=1, highlightbackground=GRIDC)
        self.eda_split_canvas.grid(row=0, column=0, sticky="nsew")
        self.eda_split_canvas.bind("<Configure>", self._draw_eda_split)
        self.eda_split_counts = {}

    def _refresh_tab2(self):
        reports = ROOT / "reports"
        test_counts = {}
        try:
            report = (reports / "report_xgb.txt").read_text(encoding="utf-8")
        except FileNotFoundError:
            report = ""
        for line in report.splitlines():
            fields = line.split()
            if len(fields) == 5 and fields[0] in EDA_CLASSES and fields[-1].isdigit():
                test_counts[fields[0]] = int(fields[-1])
        self.eda_split_counts = {name: (test_counts[name] * 4, test_counts[name])
                                 for name in EDA_CLASSES if name in test_counts}
        total_test = sum(test_counts.values()) if len(test_counts) == len(EDA_CLASSES) else None
        self.overview_values["test"].configure(
            text="—" if total_test is None else f"{total_test:,}".replace(",", "."))
        charts = sorted(p.name for p in reports.glob("eda_*.png"))
        if self.eda_split_counts:
            charts.insert(0, EDA_SPLIT_CHART)
        self.eda_chart_menu.delete(0, "end")
        for name in charts:
            self.eda_chart_menu.add_radiobutton(
                label=name, variable=self.eda_chart_name, value=name, command=self._show_eda_image)
        self.eda_chart_picker.state(("!disabled",) if charts else ("disabled",))
        self.eda_chart_name.set(charts[0] if charts else "")
        self._show_eda_image()

        jpath = reports / "eda.json"
        panel = self.txt_eda
        panel.configure(state="normal")
        panel.delete("1.0", "end")

        def row(name, value):
            label = name.replace("Web Attack \ufffd ", "Web Attack – ")
            panel.insert("end", f"{label}\t", (), f"{value}\n", "value")

        panel.insert("end", f"{EDA_SPLIT_CHART}\n", "section")
        if self.eda_split_counts:
            panel.insert("end", "Lớp\tTrain ước tính\tTest ghi nhận\n", ("split_row", "split_header"))
            for name, (train, test) in self.eda_split_counts.items():
                panel.insert("end", f"{name}\t≈{train:,}\t{test:,}\n", "split_row")
            panel.insert("end", "Số test lấy từ báo cáo XGBoost. Số train bằng số test nhân 4 "
                         "theo giả định chia 80% train và 20% test.\n", "detail")
        else:
            panel.insert("end", "Chưa có số flow từng lớp từ báo cáo XGBoost.\n", "detail")

        if jpath.exists():
            info = json.loads(jpath.read_text(encoding="utf-8"))
            self.overview_values["flows"].configure(
                text=f"{info['total_rows']:,}".replace(",", ".") if "total_rows" in info else "—")
            self.eda_updated.configure(text=f"Phân tích lúc {info.get('generated_at')}")
            values = (f"{info.get('total_rows', 0):,}", str(len(info.get("row_counts", {}))),
                      f"{info.get('sample_rows', 0):,}")
            grouped = info.get("grouped_counts", {})
            panel.insert("end", f"{len(EDA_CLASSES)} lớp được chọn để huấn luyện\n", "section")
            panel.insert("end", "Số flow trong CSV trước tiền xử lý. Bốn nhãn DoS được gộp "
                         "thành DoS. FTP-Patator và SSH-Patator được gộp thành BruteForce.\n", "detail")
            for name in EDA_CLASSES:
                row(name, f"{grouped.get(name, 0):,}")

            excluded = {name: count for name, count in grouped.items() if name not in EDA_CLASSES}
            if excluded:
                panel.insert("end", f"{len(excluded)} nhãn bị loại khỏi tập huấn luyện\n", "section")
                for name, count in excluded.items():
                    row(name, f"{count:,}")

            imbalance = info.get("imbalance_ratio")
            row("Tỷ lệ mất cân bằng", f"{imbalance:,.1f}x" if imbalance is not None else "—")
            panel.insert("end", "Lấy số flow của nhóm lớn nhất chia cho nhóm nhỏ nhất sau khi "
                         "gộp, tính cả nhãn bị loại khỏi tập huấn luyện.\n", "detail")

            labels = info.get("label_counts", {})
            panel.insert("end", f"Phân bố nhãn gốc trong CSV ({len(labels)} nhãn)\n", "section")
            for name, count in list(labels.items())[:15]:
                row(name, f"{count:,}")

            panel.insert("end", "Số flow theo tệp\n", "section")
            for n, c in info.get("row_counts", {}).items():
                row(n, f"{c:,}")
            panel.insert("end", "Chất lượng dữ liệu mẫu\n", "section")
            row("Ô NaN", f"{info.get('nan_cells_in_sample', 0):,}")
            row("Dòng trùng lặp", f"{info.get('duplicate_rows_in_sample', 0):,}")
            summ = info.get("numeric_summary", {})
            if summ:
                panel.insert("end", "Thống kê đặc trưng trong mẫu\n", "section")
                for k, s in summ.items():
                    panel.insert("end", f"{k}\n", (), f"Trung bình {s['mean']:.2f}  ·  "
                                 f"Trung vị {s['median']:.2f}  ·  Tối đa {s['max']:.2f}\n", "detail")
        else:
            self.overview_values["flows"].configure(text="—")
            self.eda_updated.configure(text="Chưa có báo cáo EDA")
            values = ("—", "—", "—")
            panel.insert("end", "Chọn Chạy phân tích EDA khi đã có dữ liệu trong thư mục data/.")
        for label, value in zip(self.eda_values, values):
            label.configure(text=value)
        labels_path = ROOT / "models" / "classes.json"
        classes = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else []
        self.dataset_classes.configure(text=f"{len(classes)} lớp huấn luyện" if classes else "")
        panel.yview_moveto(0)
        panel.configure(state="disabled")

    def _draw_eda_split(self, _event=None):
        canvas = self.eda_split_canvas
        canvas.delete("all")
        if not self.eda_split_counts:
            return

        width = canvas.winfo_width()
        height = canvas.winfo_height()
        step = min(74, max(32, (height - 116) // len(self.eda_split_counts)))
        top = max(13, (height - 96 - step * len(self.eda_split_counts)) // 3)
        x0 = 96
        bar_width = max(1, width - x0 - 102)
        bar_h = min(16, max(8, (step - 14) // 2))
        maximum = max(1, max(train for train, _ in self.eda_split_counts.values()))
        colors = ACCENT, SECONDARY
        canvas.create_text(16, top, text=EDA_SPLIT_CHART, anchor="nw",
                           fill=FG, font=(FONT_UI, 13, "bold"))
        for x, color, label in zip((16, 166), colors, ("Train ước tính", "Test ghi nhận")):
            canvas.create_rectangle(x, top + 36, x + 11, top + 47, fill=color, outline="")
            canvas.create_text(x + 17, top + 41, text=label, anchor="w", fill=MUTED, font=(FONT_UI, 9))

        y = top + 69
        for name, (train, test) in self.eda_split_counts.items():
            canvas.create_text(x0 - 10, y + bar_h + 2, text=name, anchor="e", fill=FG, font=(FONT_UI, 10))
            for offset, count, color, prefix in zip((0, bar_h + 5), (train, test), colors, ("≈", "")):
                right = x0 + bar_width * count / maximum
                canvas.create_rectangle(x0, y + offset, right, y + offset + bar_h, fill=color, outline="")
                formatted = f"{count:,}".replace(",", ".")
                canvas.create_text(right + 7, y + offset + bar_h / 2, text=f"{prefix}{formatted}",
                                   anchor="w", fill=FG, font=(FONT_MONO, 9))
            y += step
        canvas.create_text(16, y + 10, text="Nguồn test: XGBoost. Train ước tính theo tỷ lệ 80/20.",
                           anchor="nw", fill=MUTED, font=(FONT_UI, 9), width=max(1, width - 32))

    def _show_eda_image(self):
        name = self.eda_chart_name.get()
        if name == EDA_SPLIT_CHART:
            self.eda_image_view.grid_remove()
            self.eda_split_canvas.grid()
            self._draw_eda_split()
            return
        self.eda_split_canvas.grid_remove()
        self.eda_image_view.grid()
        png = ROOT / "reports" / name
        if HAS_MPL_TK:
            self.ax_eda.clear()
            if not name or not png.exists():
                self.ax_eda.text(0.5, 0.5, "Chua co bieu do EDA", ha="center", va="center",
                                 color=FG)
                self.ax_eda.axis("off")
            else:
                self.ax_eda.imshow(mpimg.imread(png))
                self.ax_eda.axis("off")
            self.canvas_eda.draw_idle()
        else:
            if name and png.exists():
                self._photo_eda = tk.PhotoImage(master=self, file=str(png))
                self.lbl_eda.configure(image=self._photo_eda)
            else:
                self.lbl_eda.configure(image="", text="Chua co bieu do EDA", fg="#9fb2c8",
                                       bg=PANEL)

    def _run_eda(self):
        def job():
            self.event_q.put(("status", "Dang chay EDA (doc du lieu, doan doi phut) ..."))
            try:
                from eda import generate_eda
                generate_eda(ROOT / "data", ROOT / "reports", sample_per_file=150_000)
                self.event_q.put(("eda_done", None))
                self.event_q.put(("status", "EDA hoan tat"))
            except Exception as e:  # noqa: BLE001
                self.event_q.put(("status", f"Loi EDA: {e}"))
        threading.Thread(target=job, daemon=True).start()

    # ------------------------------------------------------------------ TAB 3
    def _build_tab3(self):
        f = self.tab3
        toolbar = ttk.Frame(f, style="Dashboard.TFrame")
        toolbar.pack(fill="x", padx=10, pady=(8, 4))
        controls = tk.Frame(toolbar, bg=PANEL)
        controls.pack(anchor="w", padx=8, pady=5)

        card_label = tk.Label(controls, text="Card mạng", bg=PANEL, fg=FG, font=(FONT_UI, 9, "bold"))
        self.cmb_iface = ttk.Combobox(controls, values=list_interfaces(), state="readonly", width=8)
        self.cmb_iface.current(0)
        self.btn_live = ttk.Button(controls, text="Bắt gói trực tiếp", style="Toolbar.Primary.TButton",
                                   command=self._start_live_iface)
        self.var_dir = tk.StringVar(value=str(Path.home() / "nids" / "flows"))
        csv_label = tk.Label(controls, text="CSV", bg=PANEL, fg=FG)
        csv_path = ttk.Entry(controls, textvariable=self.var_dir, width=30)
        pick_dir = ttk.Button(controls, text="…", style="Toolbar.TButton", command=self._pick_dir)
        self.btn_start = ttk.Button(controls, text="Theo dõi", style="Toolbar.TButton",
                                    command=self._start_monitor)
        self.btn_stop = ttk.Button(controls, text="Tạm dừng", style="Toolbar.TButton",
                                   command=self._stop_monitor, state="disabled")
        reset = ttk.Button(controls, text="Đặt lại", style="Toolbar.TButton", command=self._reset_monitor)
        replay = ttk.Button(controls, text="Phát lại CSV…", style="Toolbar.TButton", command=self._pick_replay)
        threshold_label = tk.Label(controls, text="Ngưỡng", bg=PANEL, fg=FG)
        self.var_threshold = tk.StringVar(value="0.35")
        threshold = ttk.Spinbox(controls, from_=0.1, to=0.99, increment=0.05, width=4,
                                textvariable=self.var_threshold)
        self.var_show_benign = tk.BooleanVar(value=False)
        show_benign = ttk.Checkbutton(controls, text="Hiện lành tính", style="Toolbar.TCheckbutton",
                                     variable=self.var_show_benign)
        for column, widget in enumerate((
            card_label, self.cmb_iface, self.btn_live, csv_label, csv_path, pick_dir,
            self.btn_start, self.btn_stop, reset, replay, threshold_label, threshold, show_benign,
        )):
            widget.grid(row=0, column=column, sticky="ew", padx=(0, 3))
        controls.columnconfigure(csv_path.grid_info()["column"], weight=1)

        body = tk.Frame(f, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        # trái: bảng lưu lượng real-time (chỉ hiện lưu lượng chạy, không hiện cột dự đoán)
        left = ttk.Frame(body, style="Dashboard.TFrame")
        left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="Lưu lượng mạng đang chạy (Real-time)", bg=PANEL, fg=FG,
                 font=(FONT_UI, 10, "bold")).pack(anchor="w", pady=(0, 4))
        cols = ("time", "src", "dst", "port", "pkts", "bytes")
        self.tree_flow = ttk.Treeview(left, style="Live.Treeview", columns=cols, show="headings", height=18)
        for cid, txt, w in zip(cols, ("Thời gian", "Nguồn", "Đích", "Port", "Gói tin", "Dung lượng (B)"),
                               (80, 130, 130, 65, 80, 105)):
            self.tree_flow.heading(cid, text=txt)
            self.tree_flow.column(cid, width=w, anchor="w")
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.tree_flow.yview)
        self.tree_flow.configure(yscrollcommand=vsb.set)
        self.tree_flow.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")
        self.tree_flow.tag_configure("flow", background=PANEL, foreground=FG)

        # phải: banner cảnh báo tự động + log bằng chứng + bộ đếm + biểu đồ
        right = ttk.Frame(body, style="Dashboard.TFrame")
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.lbl_alert_banner = tk.Label(
            right, text="Trạng thái: An toàn — Chưa phát hiện tấn công",
            bg=ACCENT_TINT, fg=ACCENT, anchor="w", padx=8, pady=5,
            font=(FONT_UI, 9, "bold"), relief="solid", borderwidth=1)
        self.lbl_alert_banner.pack(fill="x", pady=(0, 6))
        self.lbl_alert_banner.bind("<Configure>", lambda event: self.lbl_alert_banner.configure(
            wraplength=max(event.width - 16, 1)))
        tk.Label(right, text="Cảnh báo tấn công · Thời gian và bằng chứng", bg=PANEL, fg=BAD,
                 font=(FONT_UI, 10, "bold")).pack(anchor="w", pady=(0, 4))
        self.txt_alert = scrolledtext.ScrolledText(right, width=58, height=10, bg=LOG_SURFACE,
                                                   fg=LOG_TEXT, insertbackground=LOG_TEXT,
                                                   relief="solid", borderwidth=1,
                                                   font=(FONT_MONO, 9))
        self._alert_glow_timer = None
        self.txt_alert.frame.configure(highlightthickness=1, highlightbackground=ALERT_BORDER,
                                       highlightcolor=ALERT_BORDER)
        self.txt_alert.pack(fill="x")

        def fit_alert_panel(event):
            lines = min(10, 5 + max(0, event.height - 440) // 32)
            if int(self.txt_alert["height"]) != lines:
                self.txt_alert.configure(height=lines)

        body.bind("<Configure>", fit_alert_panel)

        stats = tk.Frame(right, bg=PANEL)
        stats.pack(fill="x", pady=6)
        self.lbl_benign = tk.Label(stats, text="Benign: 0", bg=PANEL, fg=ACCENT,
                                   font=(FONT_UI, 11, "bold"))
        self.lbl_benign.pack(side="left", padx=(0, 14))
        self.lbl_attack = tk.Label(stats, text="Attack: 0", bg=PANEL, fg=BAD,
                                   font=(FONT_UI, 11, "bold"))
        self.lbl_attack.pack(side="left")

        if HAS_MPL_TK:
            self.fig_live = Figure(figsize=(4.8, 2.6), dpi=100, facecolor=PANEL)
            self.ax_live = self.fig_live.add_subplot(111)
            self.canvas_live = FigureCanvasTkAgg(self.fig_live, master=right)
            self.canvas_live.get_tk_widget().pack(fill="both", expand=True)
        else:
            self.canvas_live_bar = tk.Canvas(right, width=430, height=210, bg=PANEL,
                                             highlightthickness=0)
            self.canvas_live_bar.pack(fill="both", expand=True)

    def _pick_dir(self):
        d = filedialog.askdirectory()
        if d:
            self.var_dir.set(d)

    def _pick_replay(self):
        p = filedialog.askopenfilename(initialdir=str(ROOT / "data"),
                                       filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not p:
            return
        self._start_worker(Path(p))
        self.set_status(f"Dang phat lai {Path(p).name} (tab: Phat hien real-time)")

    def _start_live_iface(self):
        iface = self.cmb_iface.get() or "any"
        svcs = ensure_lab_services()
        self._start_worker(None, iface=iface)
        svc_msg = f" | Dịch vụ: {', '.join(svcs)}" if svcs else ""
        self.set_status(f"Đang bắt gói trực tiếp trên '{iface}'{svc_msg}")

    def _start_monitor(self):
        svcs = ensure_lab_services()
        self._start_worker(None)
        svc_msg = f" | Dịch vụ: {', '.join(svcs)}" if svcs else ""
        self.set_status(f"Đang theo dõi {self.var_dir.get()}{svc_msg}")

    def _start_worker(self, replay: Path | None, iface: str | None = None):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Đang chạy", "Bộ phát hiện đang chạy. Nhấn 'Tạm dừng' trước.")
            return
        self.stop_event.clear()
        self.reset_event.clear()
        self.event_q = q.Queue(maxsize=4000)
        self.worker = DetectorWorker(
            ROOT / "models", Path(self.var_dir.get()).expanduser(), replay,
            float(self.var_threshold.get()), self.var_show_benign.get(),
            speed=0, event_q=self.event_q, stop_event=self.stop_event, iface=iface,
            reset_event=self.reset_event)
        self.worker.start()
        self.btn_start["state"], self.btn_live["state"], self.btn_stop["state"] = "disabled", "disabled", "normal"

    def _stop_monitor(self):
        self.stop_event.set()
        self.btn_start["state"], self.btn_live["state"], self.btn_stop["state"] = "normal", "normal", "disabled"
        self.set_status("Đang tạm dừng ...")

    def _reset_monitor(self):
        """Xóa sạch hàng đợi, bộ nhớ đệm worker, bảng lưu lượng, log cảnh báo, bộ đếm và biểu đồ."""
        self.reset_event.set()
        try:
            while True:
                self.event_q.get_nowait()
        except q.Empty:
            pass
        self.n_benign, self.n_attack = 0, 0
        self.counts.clear()
        self.tree_flow.delete(*self.tree_flow.get_children())
        self.txt_alert.delete("1.0", "end")
        self._set_alert_glow()
        self.lbl_benign["text"] = "Benign: 0"
        self.lbl_attack["text"] = "Attack: 0"
        self.lbl_alert_banner.configure(
            text="Trạng thái: An toàn — Chưa phát hiện tấn công",
            bg=ACCENT_TINT, fg=ACCENT, font=(FONT_UI, 9, "bold"))
        self._draw_live_chart()
        self.set_status("Đã reset sạch bộ đếm, bộ đệm và nhật ký — sẵn sàng bắt lại từ đầu.")

    # ------------------------------------------------------------------ sự kiện
    def _poll_events(self):
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        try:
            while True:
                kind, payload = self.event_q.get_nowait()
                if kind == "batch":
                    self._handle_batch(payload)
                elif kind == "status":
                    self.set_status(payload)
                elif kind == "eda_done":
                    self._refresh_tab2()
                elif kind == "done":
                    self.set_status(payload)
                    self.btn_start["state"], self.btn_live["state"], self.btn_stop["state"] = "normal", "normal", "disabled"
        except q.Empty:
            pass
        except tk.TclError:
            return  # cửa sổ đang đóng
        self.after(150, self._poll_events)

    def _handle_batch(self, rows: list[dict]):
        try:
            self._handle_batch_inner(rows)
        except tk.TclError:
            return  # cửa sổ đang đóng

    def _handle_batch_inner(self, rows: list[dict]):
        children_added = False
        new_alert = False
        for item in rows:
            if item["label"] == "BENIGN":
                self.n_benign += 1
            else:
                self.n_attack += 1
                self.counts[item["label"]] = self.counts.get(item["label"], 0) + 1
            if item.get("alert"):
                self.lbl_alert_banner.configure(
                    text=item.get("banner") or "PHÁT HIỆN TẤN CÔNG!",
                    bg=ALERT_TINT, fg=BAD, font=(FONT_UI, 11, "bold"))
                self.txt_alert.insert("end", item["alert"] + "\n")
                self.txt_alert.see("end")
                new_alert = True
            if item.get("display"):
                self.tree_flow.insert("", 0, values=(
                    item["time"], item["src"], item["dst"], item["port"],
                    item["pkts"], item["bytes"]), tags=("flow",))
                children_added = True
        # giữ tối đa 400 dòng hiển thị
        kids = self.tree_flow.get_children()
        if len(kids) > 400:
            for k in kids[400:]:
                self.tree_flow.delete(k)
        if children_added:
            self.tree_flow.see(self.tree_flow.get_children()[0])
        self.lbl_benign["text"] = f"Benign: {self.n_benign:,}"
        self.lbl_attack["text"] = f"Attack: {self.n_attack:,}"
        if new_alert:
            self._set_alert_glow(active=True)
        self._draw_live_chart()

    def _set_alert_glow(self, active=False):
        if self._alert_glow_timer is not None:
            self.after_cancel(self._alert_glow_timer)
            self._alert_glow_timer = None
        color = ALERT_GLOW if active else ALERT_BORDER
        self.txt_alert.frame.configure(highlightbackground=color, highlightcolor=color)
        if active:
            self._alert_glow_timer = self.after(550, self._set_alert_glow)

    def _draw_live_chart(self):
        labels = list(self.counts)
        vals = [self.counts[k] for k in labels]
        colors = [ATTACK_COLOR.get(k, BAD) for k in labels]
        if HAS_MPL_TK:
            self.ax_live.clear()
            self.ax_live.set_facecolor(PANEL)
            self.ax_live.bar(labels, vals, color=colors or [FG])
            self.ax_live.set_title("Số flow tấn công phát hiện theo loại", fontsize=9.5,
                                   color=FG, fontweight="bold")
            self.ax_live.grid(axis="y", color=GRIDC, alpha=0.5, linestyle="--")
            self.ax_live.tick_params(colors=FG, labelsize=8.5)
            for s in self.ax_live.spines.values():
                s.set_color(GRIDC)
            self.fig_live.tight_layout()
            self.canvas_live.draw_idle()
        else:
            canvas = self.canvas_live_bar
            canvas.delete("all")
            w, h = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 150)
            canvas.create_text(w // 2, 14, text="So flow tan cong phat hien theo loai",
                               fill=FG, font=("TkDefaultFont", 10, "bold"))
            if not labels:
                canvas.create_text(w // 2, h // 2 + 10, text="Chua phat hien tan cong nao",
                                   fill="#9fb2c8", font=("TkDefaultFont", 10))
                return
            vmax = max(max(vals), 1)
            y = 44
            for name, v, col in zip(labels, vals, colors):
                canvas.create_text(10, y + 8, text=name, fill=FG, font=("TkDefaultFont", 9),
                                   anchor="w")
                bw = int((w - 120) * v / vmax)
                canvas.create_rectangle(90, y, 90 + max(bw, 2), y + 16, fill=col, outline="")
                canvas.create_text(98 + max(bw, 2), y + 8, text=f"{v:,}", fill=FG,
                                   font=("TkDefaultFont", 9), anchor="w")
                y += 30


def main() -> int:
    ap = argparse.ArgumentParser(description="NIDS GUI (Kali)")
    ap.add_argument("--smoke", action="store_true", help="Mo giao dien 3 giay roi tu dong tat")
    args = ap.parse_args()
    try:
        app = App(smoke=args.smoke)
    except tk.TclError as e:
        print("Khong mo duoc Tkinter:", e)
        print("Tren Kali hay chay: sudo apt install python3-tk")
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
