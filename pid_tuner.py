"""Interactive experiments using pid.py. Python standard library only."""
import csv
import math
import random
from dataclasses import dataclass, fields
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pid import ArmModel, ArmPlant, PID_Controller, QuinticTrajectory


@dataclass(frozen=True)
class Settings:
    kp: float = 20.0
    ki: float = 6.0
    kd: float = 5.0
    target_deg: float = 90.0
    duration: float = 2.0
    total_time: float = 15.0
    torque_limit: float = 15.0
    integral_limit: float = 12.0  # Raw error integral, rad*s.
    filter_tau: float = 0.01
    noise: bool = False
    filtering: bool = True
    trajectory: str = "五次平滑轨迹"


@dataclass
class Sample:
    time: float
    q_ref: float
    dq_ref: float
    q: float
    dq: float
    q_meas: float
    dq_meas: float
    dq_filtered: float
    error: float
    p_term: float
    i_term: float
    d_term: float
    raw_torque: float
    torque: float


@dataclass
class Result:
    settings: Settings
    samples: list
    rmse_deg: float
    final_error_deg: float
    saturation_percent: float
    overshoot_deg: float


def simulate(settings):
    """Reset all state and use identical noise for parameter comparisons."""
    numeric = [getattr(settings, f.name) for f in fields(settings) if f.type is float]
    if not all(math.isfinite(v) for v in numeric):
        raise ValueError("所有参数必须为有限数值")
    if min(settings.kp, settings.ki, settings.kd) < 0:
        raise ValueError("PID 增益不能为负")
    if not 0.5 <= settings.total_time <= 60:
        raise ValueError("仿真时长范围：0.5～60 秒")
    if settings.duration <= 0 or settings.torque_limit <= 0:
        raise ValueError("运动时长和力矩上限必须大于 0")
    if settings.integral_limit < 0 or settings.filter_tau < 0:
        raise ValueError("积分限幅和滤波时间常数不能为负")
    dt = 0.01
    plant = ArmPlant(ArmModel(1.0, 1.0, 0.5), damping=0.1, dt=dt)
    controller = PID_Controller(settings.kp, settings.ki, settings.kd, dt,
                                settings.torque_limit, settings.integral_limit)
    trajectory = QuinticTrajectory(0, math.radians(settings.target_deg), 0.5, settings.duration)
    rng = random.Random(20261207)
    q = dq = 0.0
    samples = []
    steps = round(settings.total_time / dt)
    for k in range(steps + 1):
        t = k * dt
        q_ref, dq_ref, _ = trajectory.evaluate(t)
        if settings.trajectory == "位置阶跃":
            q_ref = math.radians(settings.target_deg) if t >= 0.5 else 0.0
            dq_ref = 0.0  # Explicit velocity target; no derivative of the step.
        q_m = q + (rng.gauss(0, 0.01) if settings.noise else 0)
        v_m = dq + (rng.gauss(0, 0.01) if settings.noise else 0)
        torque = controller.compute(q_ref, dq_ref, q_m, v_m,
                                    tf=settings.filter_tau if settings.filtering else None)
        v_f = controller.dq_prev_error if settings.filtering else v_m
        p = settings.kp * (q_ref-q_m)
        i = settings.ki * controller.integral_error
        d = settings.kd * (dq_ref-v_f)
        samples.append(Sample(t, q_ref, dq_ref, q, dq, q_m, v_m, v_f,
                              q_ref-q, p, i, d, p+i+d, torque))
        if k < steps:
            q, dq = plant.calculate(torque, q, dq)
        if not math.isfinite(q+dq) or abs(q)+abs(dq) > 1e8:
            raise ValueError("当前参数导致数值发散，请减小增益后重试")
    rmse = math.degrees(math.sqrt(sum(s.error**2 for s in samples)/len(samples)))
    saturation = 100*sum(abs(s.torque) >= settings.torque_limit-1e-9
                         for s in samples)/len(samples)
    direction = 1 if settings.target_deg >= 0 else -1
    target = math.radians(settings.target_deg)
    overshoot = max(0.0, max(direction*(s.q-target) for s in samples))
    return Result(settings, samples, rmse, math.degrees(samples[-1].error),
                  saturation, math.degrees(overshoot))


def export_csv(result, path):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([f.name for f in fields(Sample)])
        for sample in result.samples:
            writer.writerow([getattr(sample, f.name) for f in fields(Sample)])


BG, INK = "#f3f5f8", "#172a3a"
BLUE, ORANGE, GREEN, GREY = "#2369dc", "#d46912", "#16836e", "#7d8794"
PURPLE = "#8051bb"


def angle_limits(settings):
    """Depends only on the planned movement, never on PID or actual response."""
    margin = max(15.0, abs(settings.target_deg)*0.2)
    return min(0.0, settings.target_deg)-margin, max(0.0, settings.target_deg)+margin


def plot_limits(series, fixed=None):
    if fixed is not None:
        return fixed
    values = [v for _, _, ys, _, _ in series for v in ys]
    lo, hi = min(0, min(values)), max(0, max(values))
    span = max(hi-lo, 1)
    return lo-0.08*span, hi+0.08*span


def clip_vertical_segments(points, top, bottom):
    """Clip line geometry, rather than clamp data into misleading flat lines."""
    segments = []
    active = []
    for index in range(0, len(points)-2, 2):
        x0, y0, x1, y1 = points[index:index+4]
        dy = y1-y0
        if dy == 0:
            enter, leave = (0.0, 1.0) if top <= y0 <= bottom else (1.0, 0.0)
        else:
            a, b = sorted(((top-y0)/dy, (bottom-y0)/dy))
            enter, leave = max(0.0, a), min(1.0, b)
        if enter > leave:
            if active:
                segments.append(active)
                active = []
            continue
        start = [x0+enter*(x1-x0), max(top, min(bottom, y0+enter*dy))]
        end = [x0+leave*(x1-x0), max(top, min(bottom, y0+leave*dy))]
        if active and all(abs(a-b) < 1e-8 for a, b in zip(active[-2:], start)):
            active.extend(end)
        else:
            if active:
                segments.append(active)
            active = start+end
    if active:
        segments.append(active)
    return segments


class TimeChart(tk.Canvas):
    def __init__(self, parent, title, unit):
        super().__init__(parent, bg="white", highlightthickness=0)
        self.title, self.unit, self.series = title, unit, []
        self.y_limits = None
        self.bind("<Configure>", lambda event: self.draw())
        self.bind("<Motion>", self.hover)
        self.bind("<Leave>", lambda event: self.delete("hover"))

    def set_series(self, series, y_limits=None):
        self.series = series
        self.y_limits = y_limits
        self.draw()

    def draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 150 or h < 130 or not self.series:
            return
        left, right, top, bottom = 64, w-18, 66, h-36
        lo, hi = plot_limits(self.series, self.y_limits)
        xmax = max(ts[-1] for _, ts, _, _, _ in self.series)
        self.geometry_data = left, right, top, bottom, lo, hi, xmax
        self.create_text(14, 14, text=f"{self.title}  ({self.unit})", anchor="nw",
                         fill=INK, font=("Microsoft YaHei UI", 11, "bold"))
        lx = 14
        for name, _, _, color, dashed in self.series:
            if not name:
                continue
            self.create_line(lx, 46, lx+17, 46, fill=color, width=2,
                             dash=(5, 3) if dashed else ())
            self.create_text(lx+22, 46, text=name, anchor="w", fill=INK,
                             font=("Microsoft YaHei UI", 9))
            lx += 22 + max(42, len(name)*12)
        for k in range(5):
            ratio = k/4
            y = bottom-ratio*(bottom-top)
            self.create_line(left, y, right, y, fill="#e6eaf0")
            self.create_text(left-7, y, text=f"{lo+ratio*(hi-lo):.1f}", anchor="e",
                             fill=GREY, font=("Segoe UI", 9))
            self.create_text(left+ratio*(right-left), bottom+15, text=f"{ratio*xmax:g}",
                             fill=GREY, font=("Segoe UI", 9))
        self.create_text(right, h-5, text="时间 (s)", anchor="se", fill=GREY,
                         font=("Microsoft YaHei UI", 9))
        # Render the target last so an overlapping actual/baseline cannot hide it.
        for name, ts, ys, color, dashed in sorted(self.series, key=lambda s: s[0] == "目标"):
            stride = max(1, len(ts)//max(100, int((right-left)*2)))
            indices = list(range(0, len(ts), stride))
            if indices[-1] != len(ts)-1:
                indices.append(len(ts)-1)
            points = []
            for i in indices:
                points.extend((left+ts[i]/xmax*(right-left),
                               bottom-(ys[i]-lo)/(hi-lo)*(bottom-top)))
            for segment in clip_vertical_segments(points, top, bottom):
                self.create_line(*segment, fill=color, width=1.8,
                                 dash=(5, 3) if dashed else (), tags=(f"curve:{name}",))

    def hover(self, event):
        self.delete("hover")
        if not hasattr(self, "geometry_data") or not self.series:
            return
        left, right, top, bottom, lo, hi, xmax = self.geometry_data
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return
        t = (event.x-left)/(right-left)*xmax
        self.create_line(event.x, top, event.x, bottom, fill=GREY, dash=(2, 3), tags="hover")
        text = [f"t={t:.2f}s"]
        for name, ts, ys, _, _ in self.series:
            if not name or t > ts[-1]:
                continue
            index = min(len(ts)-1, max(0, round(t/ts[-1]*(len(ts)-1))))
            text.append(f"{name}:{ys[index]:.2f}")
        label = self.create_text(left+5, top+4, text=" | ".join(text), anchor="nw",
                                 fill=INK, font=("Microsoft YaHei UI", 9), tags="hover")
        rect = self.create_rectangle(*self.bbox(label), fill="white", outline="", tags="hover")
        self.tag_lower(rect, label)


class PIDTuner:
    def __init__(self, root):
        self.root = root
        root.title("PID 机械臂实验台")
        root.geometry(f"{min(1400, root.winfo_screenwidth()-80)}x{min(940, root.winfo_screenheight()-100)}")
        root.minsize(1020, 700)
        root.configure(bg=BG)
        self.result = self.baseline = self.pending = None
        self.variables = {}
        self.status, self.metrics, self.capacity = (tk.StringVar() for _ in range(3))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=INK, font=("Microsoft YaHei UI", 10))
        style.configure("TCheckbutton", background=BG, font=("Microsoft YaHei UI", 10))
        style.configure("TButton", font=("Microsoft YaHei UI", 10), padding=(8, 6))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        shell = ttk.Frame(root, padding=16)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="PID 机械臂实验台", style="Title.TLabel").pack(anchor="w")
        ttk.Label(shell, text="改参数后从初始状态重新仿真；相同噪声种子便于比较。鼠标移到曲线上可读数。").pack(anchor="w", pady=(4, 12))
        content = ttk.Frame(shell)
        content.pack(fill="both", expand=True)
        side_panel = ttk.Frame(content, width=298)
        side_panel.pack(side="left", fill="y", padx=(0, 12))
        side_panel.pack_propagate(False)
        side_canvas = tk.Canvas(side_panel, bg=BG, highlightthickness=0, width=280)
        scroll = ttk.Scrollbar(side_panel, orient="vertical", command=side_canvas.yview)
        scroll.pack(side="right", fill="y")
        side_canvas.pack(side="left", fill="both", expand=True)
        side_canvas.configure(yscrollcommand=scroll.set)
        sidebar = ttk.Frame(side_canvas)
        side_id = side_canvas.create_window(0, 0, window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", lambda event: side_canvas.configure(scrollregion=side_canvas.bbox("all")))
        side_canvas.bind("<Configure>", lambda event: side_canvas.itemconfigure(side_id, width=event.width))
        defaults = Settings()
        for field in ("kp", "ki", "kd"):
            row = ttk.Frame(sidebar)
            row.pack(fill="x", pady=(0, 8))
            value = tk.DoubleVar(value=getattr(defaults, field))
            self.variables[field] = value
            ttk.Label(row, text=field.upper()).pack(side="left")
            entry = ttk.Entry(row, textvariable=value, width=9)
            entry.pack(side="right")
            entry.bind("<Return>", self.schedule)
            entry.bind("<FocusOut>", self.schedule)
            ttk.Scale(sidebar, from_=0, to={"kp": 100, "ki": 40, "kd": 30}[field],
                       variable=value, command=lambda x, key=field: self.gain_changed(key, x)).pack(fill="x", pady=(0, 10))
        presets = ttk.Frame(sidebar)
        presets.pack(fill="x", pady=(0, 12))
        for label, gains in [("仅 P", (20, 0, 0)), ("PD", (20, 0, 5)), ("PID", (20, 6, 5))]:
            ttk.Button(presets, text=label, command=lambda g=gains: self.preset(g)).pack(
                side="left", expand=True, fill="x", padx=2)
        for field, label in [
            ("target_deg", "目标角度 (°)"), ("duration", "运动时长 (s)"),
            ("total_time", "仿真时长 (s)"), ("torque_limit", "力矩上限 (N·m)"),
            ("integral_limit", "积分误差限幅 (rad·s)"), ("filter_tau", "滤波时间常数 (s)"),
        ]:
            row = ttk.Frame(sidebar)
            row.pack(fill="x", pady=4)
            value = tk.DoubleVar(value=getattr(defaults, field))
            self.variables[field] = value
            ttk.Label(row, text=label).pack(side="left")
            entry = ttk.Entry(row, textvariable=value, width=8)
            entry.pack(side="right")
            entry.bind("<Return>", self.schedule)
            entry.bind("<FocusOut>", self.schedule)
        mode = tk.StringVar(value=defaults.trajectory)
        self.variables["trajectory"] = mode
        ttk.Label(sidebar, text="轨迹形式（0.5 s 开始）").pack(anchor="w", pady=(10, 3))
        box = ttk.Combobox(sidebar, textvariable=mode, state="readonly",
                           values=("五次平滑轨迹", "位置阶跃"))
        box.pack(fill="x")
        box.bind("<<ComboboxSelected>>", self.schedule)
        for field, label in [("noise", "测量噪声（标准差 0.01）"), ("filtering", "启用速度低通滤波")]:
            value = tk.BooleanVar(value=getattr(defaults, field))
            self.variables[field] = value
            ttk.Checkbutton(sidebar, text=label, variable=value, command=self.schedule).pack(anchor="w", pady=(8, 0))
        self.angle_autoscale = tk.BooleanVar(value=False)
        ttk.Checkbutton(sidebar, text="角度轴自动缩放", variable=self.angle_autoscale,
                        command=self.apply_pending).pack(anchor="w", pady=(8, 0))
        ttk.Label(sidebar, textvariable=self.capacity, wraplength=275,
                   font=("Microsoft YaHei UI", 9)).pack(fill="x", pady=(12, 8))
        actions = ttk.Frame(sidebar)
        actions.pack(fill="x")
        ttk.Button(actions, text="保存对照", command=self.save_baseline).pack(side="left", expand=True, fill="x")
        ttk.Button(actions, text="清除对照", command=self.clear_baseline).pack(side="left", expand=True, fill="x", padx=(5, 0))
        ttk.Button(sidebar, text="导出当前 CSV…", command=self.export).pack(fill="x", pady=7)
        ttk.Label(sidebar, text="物理模型：m=1 kg，L=1 m，末端负载=0.5 kg；阻尼=0.1，步长=0.01 s。\n控制算法沿用 pid.py；无重力前馈。",
                   wraplength=275, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(5, 0))
        def bind_scroll(widget):
            widget.bind("<MouseWheel>", lambda event: side_canvas.yview_scroll(
                -int(event.delta/120), "units"))
            for child in widget.winfo_children():
                bind_scroll(child)
        bind_scroll(side_canvas)
        right = ttk.Frame(content)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, textvariable=self.metrics, font=("Microsoft YaHei UI", 11),
                   wraplength=1000).pack(fill="x", pady=(0, 10))
        panels = ttk.Frame(right)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure((0, 1), weight=1)
        panels.rowconfigure((0, 1), weight=1)
        self.charts = []
        for n, (title, unit) in enumerate([
            ("角度跟踪", "°"), ("真实位置误差", "°"),
            ("实际施加力矩", "N·m"), ("PID 分量（限幅前）", "N·m"),
        ]):
            chart = TimeChart(panels, title, unit)
            chart.grid(row=n//2, column=n%2, sticky="nsew", padx=4, pady=4)
            self.charts.append(chart)
        ttk.Label(shell, textvariable=self.status, wraplength=1300, foreground="#874812").pack(fill="x", pady=(10, 0))
        self.recompute()

    def gain_changed(self, key, value):
        self.variables[key].set(round(float(value), 2))
        self.schedule()

    def schedule(self, event=None):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(180, self.recompute)

    def preset(self, gains):
        for name, value in zip(("kp", "ki", "kd"), gains):
            self.variables[name].set(value)
        self.schedule()

    def recompute(self):
        self.pending = None
        try:
            settings = Settings(**{k: v.get() for k, v in self.variables.items()})
            result = simulate(settings)
        except (ValueError, tk.TclError, OverflowError) as error:
            self.status.set(f"参数未应用：{error}")
            return False
        self.result = result
        self.metrics.set(f"全程 RMSE {result.rmse_deg:.2f}°    末端误差 {result.final_error_deg:+.2f}°    "
                         f"越过终点 {result.overshoot_deg:.2f}°    力矩饱和 {result.saturation_percent:.1f}%")
        required = abs(9.81*math.sin(math.radians(settings.target_deg)))
        capacity = settings.ki*settings.integral_limit
        self.capacity.set(f"目标处保持力矩：{required:.2f} N·m\n当前积分力矩上限：{capacity:.2f} N·m")
        messages = []
        if settings.torque_limit < required:
            messages.append("力矩上限不足以静态保持目标姿态。")
        if capacity < required:
            messages.append("无重力前馈时，当前积分能力不足以消除目标处的静态偏差。")
        if settings.trajectory == "五次平滑轨迹" and settings.total_time < 0.5+settings.duration:
            messages.append("当前仿真在目标轨迹结束前就停止。")
        if self.baseline:
            b = self.baseline.settings
            messages.append(f"虚线对照：Kp={b.kp:g}，Ki={b.ki:g}，Kd={b.kd:g}。")
            other = [f.name for f in fields(Settings) if f.name not in ("kp", "ki", "kd")]
            if any(getattr(b, k) != getattr(settings, k) for k in other):
                messages.append("对照包含其他设置差异。")
        if self.angle_autoscale.get():
            messages.append("角度轴自动缩放已开启，目标线的屏幕高度可能随响应变化。")
        else:
            messages.append(f"角度轴固定，目标 {settings.target_deg:g}°。")
            lo, hi = angle_limits(settings)
            shown = result.samples + (self.baseline.samples if self.baseline else [])
            if any(s.q*180/math.pi < lo or s.q*180/math.pi > hi or
                   s.q_meas*180/math.pi < lo or s.q_meas*180/math.pi > hi for s in shown):
                messages.append("部分响应超出固定范围，可开启自动缩放查看完整曲线。")
        self.status.set(" ".join(messages) or "当前设置已应用。可先比较“仅 P → PD → PID”，再单独拖动一个增益。")
        self.refresh_charts()
        return True

    def refresh_charts(self):
        r = self.result
        ts = [s.time for s in r.samples]
        def values(key, degrees=False, result=r):
            return [math.degrees(getattr(s, key)) if degrees else getattr(s, key) for s in result.samples]
        angle = [("目标", ts, values("q_ref", True), ORANGE, True), ("实际", ts, values("q", True), BLUE, False)]
        if r.settings.noise:
            angle.append(("测量", ts, values("q_meas", True), GREY, False))
        error = [("误差", ts, values("error", True), BLUE, False)]
        torque = [("力矩", ts, values("torque"), BLUE, False),
                  ("±上限", [0, ts[-1]], [r.settings.torque_limit]*2, ORANGE, True),
                  ("", [0, ts[-1]], [-r.settings.torque_limit]*2, ORANGE, True)]
        if self.baseline:
            bt = [s.time for s in self.baseline.samples]
            for series, key, deg in [(angle, "q", True), (error, "error", True), (torque, "torque", False)]:
                series.append(("对照", bt, values(key, deg, self.baseline), PURPLE, True))
        terms = [(name, ts, values(key), color, False) for name, key, color in [
            ("P", "p_term", BLUE), ("I", "i_term", ORANGE), ("D", "d_term", GREEN)]]
        self.charts[0].title = f"角度跟踪 · 目标 {r.settings.target_deg:g}°"
        fixed = None if self.angle_autoscale.get() else angle_limits(r.settings)
        self.charts[0].set_series(angle, y_limits=fixed)
        for chart, series in zip(self.charts[1:], (error, torque, terms)):
            chart.set_series(series)

    def apply_pending(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        return self.recompute()

    def save_baseline(self):
        if self.apply_pending():
            self.baseline = self.result
            self.recompute()

    def clear_baseline(self):
        self.baseline = None
        self.apply_pending()

    def export(self):
        if not self.apply_pending():
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="导出当前仿真结果",
            initialdir=Path(__file__).resolve().parent, initialfile="simulation_tuned.csv",
            defaultextension=".csv", filetypes=[("CSV 文件", "*.csv")])
        if path:
            try:
                export_csv(self.result, path)
                self.status.set(f"已导出：{path}；角度 rad，速度 rad/s，力矩 N·m。")
            except OSError as error:
                messagebox.showerror("导出失败", str(error), parent=self.root)


def main():
    root = tk.Tk()
    PIDTuner(root)
    root.mainloop()


if __name__ == "__main__":
    main()
