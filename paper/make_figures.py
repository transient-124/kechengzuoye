"""按论文版心尺寸重绘全部插图（只读取已有实验结果，不重新训练）。

输出到 paper/figures/，图宽 16 cm（6.3 in），图内字号 >= 8 pt。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent.parent
TOY = ROOT / "toy_experiment" / "results"
LLM = ROOT / "llm_experiment" / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

W = 6.3

SHORT = {
    "muon_std": "Muon 标准",
    "muon_nowd": "Muon 无 wd",
    "muon_ns1": "Muon NS-1",
    "muon_ns3": "Muon NS-3",
    "sgd": "动量 SGD",
    "muon_all2d": "Muon 全 2D",
}
COLORS = {
    "muon_std": "#1f77b4",
    "muon_nowd": "#ff7f0e",
    "muon_ns1": "#17becf",
    "muon_ns3": "#2ca02c",
    "sgd": "#d62728",
    "muon_all2d": "#9467bd",
}
METHOD_ORDER = ["muon_std", "muon_nowd", "muon_ns1", "muon_ns3", "sgd", "muon_all2d"]

MUON_STYLE = {
    "muon_exact_nomom": dict(color="black", marker="o", linestyle="-", label="Muon 精确（无动量）"),
    "muon_exact": dict(color="#1f77b4", marker="s", linestyle="-", label="Muon 精确（动量 0.95）"),
    "muon_ns8": dict(color="#2ca02c", marker="^", linestyle="--", label="Muon NS-8"),
    "muon_ns5": dict(color="#17becf", marker="v", linestyle="--", label="Muon NS-5"),
    "muon_ns3": dict(color="#ff7f0e", marker="D", linestyle="-.", label="Muon NS-3"),
    "muon_ns2": dict(color="#d62728", marker="P", linestyle="-.", label="Muon NS-2"),
    "muon_ns1": dict(color="#9467bd", marker="X", linestyle=":", label="Muon NS-1"),
}
BASE_STYLE = {
    "gd": dict(color="#7f7f7f", marker="o", linestyle="-", label="GD（调参）"),
    "msgd_hb": dict(color="#8c564b", marker="s", linestyle="-", label="动量 SGD（重球，调参）"),
    "msgd_nag": dict(color="#e377c2", marker="^", linestyle="-", label="Nesterov 动量 SGD（调参）"),
    "muon_exact": MUON_STYLE["muon_exact"],
    "muon_ns5": MUON_STYLE["muon_ns5"],
}
BOUND_STYLE = dict(color="0.35", linestyle="--", linewidth=1.1, label=r"理论上界 $\sqrt{2m/T}$")


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_log(p):
    ev = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    ev.append(json.loads(line))
                except Exception:
                    pass
    return ev


def load_main():
    out = []
    for p in sorted((LLM / "summaries").glob("main_*.json")):
        s = load_json(p)
        if s and s.get("status") == "ok":
            out.append(s)
    return out


def load_ablation():
    out = []
    for p in sorted((LLM / "summaries").glob("abl_*.json")):
        s = load_json(p)
        if s and s.get("status") == "ok" and s.get("final_val_loss") is not None:
            out.append(s)
    return out


# ---------------------------------------------------------------- 图 2
def fig2(main):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55))
    for method in METHOD_ORDER:
        runs = [s for s in main if s["config"]["method"] == method and s.get("evals")]
        if not runs:
            continue
        curves = []
        for s in runs:
            ev = sorted([e for e in s["evals"] if e.get("val_loss") is not None], key=lambda e: e["tokens"])
            curves.append((np.array([e["tokens"] for e in ev], float) / 1e6,
                           np.array([e["val_loss"] for e in ev], float)))
        xs = curves[0][0]
        ys = np.stack([np.interp(xs, x, y) for x, y in curves])
        mean = ys.mean(0)
        std = ys.std(0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
        axes[0].plot(xs, mean, color=COLORS[method], label=SHORT[method])
        axes[0].fill_between(xs, np.maximum(mean - std, mean * 0.5), mean + std,
                             color=COLORS[method], alpha=0.15, lw=0)

        tcurves = []
        for s in runs:
            ev = sorted([e for e in s["evals"] if e.get("val_loss") is not None], key=lambda e: e["train_time"])
            tcurves.append((np.array([e["train_time"] for e in ev], float) / 60.0,
                            np.array([e["val_loss"] for e in ev], float)))
        tmax = min(tc[0][-1] for tc in tcurves)
        tg = np.linspace(0, tmax, 200)
        ty = np.stack([np.interp(tg, t, y) for t, y in tcurves])
        tmean = ty.mean(0)
        tstd = ty.std(0, ddof=1) if len(tcurves) > 1 else np.zeros_like(tmean)
        axes[1].plot(tg, tmean, color=COLORS[method], label=SHORT[method])
        axes[1].fill_between(tg, np.maximum(tmean - tstd, tmean * 0.5), tmean + tstd,
                             color=COLORS[method], alpha=0.15, lw=0)
    for ax, xl in zip(axes, ["训练 token 数（M）", "训练墙钟时间（分钟，不含评估）"]):
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel("验证损失（对数坐标）")
        ax.grid(True, which="both")
    axes[0].set_title("(a) 验证损失随 token 数")
    axes[1].set_title("(b) 验证损失随墙钟时间")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.16, 1, 1])
    fig.savefig(OUT / "fig2_val_loss.png")
    plt.close(fig)


# ---------------------------------------------------------------- 图 3
def fig3(abl):
    heat = {}
    for s in abl:
        if s["run_id"].startswith("abl_nslr_"):
            c = s["config"]
            heat[(int(c["ns_steps"]), float(c["lr_muon"]))] = s["final_val_loss"]
    nss = sorted({k[0] for k in heat})
    lrs = sorted({k[1] for k in heat})
    mat = np.full((len(nss), len(lrs)), np.nan)
    for i, ns in enumerate(nss):
        for j, lr in enumerate(lrs):
            mat[i, j] = heat.get((ns, lr), np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(W, 2.65), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    vmin, vmax = np.nanmin(mat), np.nanmax(mat)
    im = ax.imshow(mat, aspect="auto", cmap="viridis_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{lr:.4g}" for lr in lrs], rotation=30, ha="right")
    ax.set_yticks(range(len(nss)))
    ax.set_yticklabels([str(n) for n in nss])
    ax.set_xlabel("Muon 学习率 lr")
    ax.set_ylabel("Newton–Schulz 步数")
    ax.set_title("(a) NS 步数 × 学习率（最终验证损失）")
    for i in range(len(nss)):
        for j in range(len(lrs)):
            v = mat[i, j]
            if not np.isnan(v):
                best = v == np.nanmin(mat[i])
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if v < (vmin + vmax) / 2 else "black",
                        fontweight="bold" if best else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8)

    ax2 = axes[1]
    nm = [s for s in abl if s["run_id"].startswith("abl_nsmom_")]
    mom = {}
    for s in nm:
        c = s["config"]
        mom.setdefault(int(c["ns_steps"]), {})[float(c["momentum"])] = s["final_val_loss"]
    mns = sorted(mom)
    x = np.arange(len(mns))
    w = 0.34
    v90 = [mom[n].get(0.9, np.nan) for n in mns]
    v99 = [mom[n].get(0.99, np.nan) for n in mns]
    b1 = ax2.bar(x - w / 2, v90, w, color="#1f77b4", label="μ = 0.90")
    b2 = ax2.bar(x + w / 2, v99, w, color="#ff7f0e", label="μ = 0.99")
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            if np.isfinite(h):
                ax2.text(r.get_x() + r.get_width() / 2, h + 0.04, f"{h:.3f}",
                         ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"NS={n}" for n in mns])
    ax2.set_ylabel("最终验证损失")
    ax2.set_title("(b) 各 NS 最优 lr 下的动量对比")
    ax2.set_ylim(0, max(v99) * 1.32)
    ax2.grid(True, axis="y")
    ax2.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_ns_lr_heatmap.png")
    plt.close(fig)


# ---------------------------------------------------------------- 图 4
def fig4(abl):
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.5))

    def by_prefix(prefix):
        return [s for s in abl if s["run_id"].startswith(prefix)]

    def plot_cat(ax, runs, key, title, xlabel, logx=False, fmt="{:.3f}"):
        pts = sorted([(float(s["config"][key]), s["final_val_loss"]) for s in runs])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", color="#1f77b4", markersize=4)
        for xx, yy in pts:
            ax.annotate(fmt.format(yy), (xx, yy), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks(xs)
            ax.set_xticklabels(["0.25M", "0.5M", "1M"])
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(xlabel)
        ax.set_ylabel("最终验证损失")
        ax.set_title(title)
        ax.grid(True)
        lo, hi = min(ys), max(ys)
        pad = hi - lo + 0.3
        ax.set_ylim(lo - 0.18 * pad, hi + 0.26 * pad)

    plot_cat(axes[0, 0], by_prefix("abl_wd_"), "wd", "(a) 权重衰减（50M tokens）", "权重衰减系数 wd")
    nss = sorted({int(s["config"]["ns_steps"]) for s in by_prefix("abl_nslr_")})
    best = []
    for ns in nss:
        vals = [s["final_val_loss"] for s in by_prefix("abl_nslr_") if int(s["config"]["ns_steps"]) == ns]
        best.append(min(vals))
    axes[0, 1].plot(nss, best, marker="o", color="#2ca02c", markersize=4)
    for xx, yy in zip(nss, best):
        axes[0, 1].annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8)
    axes[0, 1].set_xlabel("Newton–Schulz 步数")
    axes[0, 1].set_ylabel("最终验证损失（各 NS 最优 lr）")
    axes[0, 1].set_title("(b) NS 步数（20M tokens）")
    axes[0, 1].set_xticks(nss)
    axes[0, 1].grid(True)
    axes[0, 1].set_ylim(min(best) - 0.15, max(best) + 0.25)
    plot_cat(axes[1, 0], by_prefix("abl_rms_"), "rms_scale", "(c) 更新 RMS 缩放（50M tokens）", "rms_scale")
    plot_cat(axes[1, 1], by_prefix("abl_batch_"), "batch_tokens", "(d) batch size（50M tokens）",
             "每步 token 数", logx=True)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(OUT / "fig4_ablations.png")
    plt.close(fig)


# ---------------------------------------------------------------- 图 5 / 图 6
def load_traj():
    return pd.read_csv(TOY / "trajectories.csv")


def _curve(traj, m, kappa, method, T):
    g = traj[(traj.m == m) & (traj.kappa == kappa) & (traj.method == method) & (traj["T"] == T)]
    out = g.groupby("t")["avg_nuc_cum"].agg(["mean", "std"]).reset_index().sort_values("t")
    out["std"] = out["std"].fillna(0.0)
    return out


def fig5(traj):
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.2))
    Tmap = {32: 6400, 128: 3200}
    muon_methods = ["muon_exact_nomom", "muon_exact", "muon_ns8", "muon_ns5",
                    "muon_ns3", "muon_ns2", "muon_ns1"]
    base_methods = ["gd", "msgd_hb", "msgd_nag", "muon_exact", "muon_ns5"]
    panels = [
        (axes[0, 0], 32, "muon", "(a) m = 32，κ = 100：Muon 变体"),
        (axes[0, 1], 32, "base", "(b) m = 32，κ = 100：与基线对比"),
        (axes[1, 0], 128, "muon", "(c) m = 128，κ = 100：Muon 变体"),
        (axes[1, 1], 128, "base", "(d) m = 128，κ = 100：与基线对比"),
    ]
    for ax, m, kind, title in panels:
        T = Tmap[m]
        methods = muon_methods if kind == "muon" else base_methods
        for method in methods:
            cur = _curve(traj, m, 100, method, T)
            st = MUON_STYLE.get(method) or BASE_STYLE.get(method)
            ax.plot(cur["t"], cur["mean"], color=st["color"], marker=st["marker"],
                    linestyle=st["linestyle"], markersize=3.2, linewidth=1.1, label=st["label"])
        tt = np.array([1, T], float)
        ax.plot(tt, np.sqrt(2.0 * m / tt), **BOUND_STYLE)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("迭代步数 t")
        ax.set_title(title)
        ax.grid(True, which="both")
        if kind == "muon":
            ax.set_ylabel(r"平均核范数梯度 $\frac{1}{t}\sum_{s=1}^{t}\|G_s\|_*$")
    import matplotlib.lines as mlines
    handles, labels = [], []
    for name in muon_methods + ["gd", "msgd_hb", "msgd_nag"]:
        st = MUON_STYLE.get(name) or BASE_STYLE.get(name)
        handles.append(mlines.Line2D([], [], color=st["color"], marker=st["marker"],
                                     linestyle=st["linestyle"], markersize=3.2, linewidth=1.1))
        labels.append(st["label"])
    handles.append(mlines.Line2D([], [], **BOUND_STYLE))
    labels.append(BOUND_STYLE["label"])
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=[0, 0.16, 1, 1], h_pad=1.0, w_pad=1.2)
    fig.savefig(OUT / "fig5_toy_convergence.png")
    plt.close(fig)


def fig6(traj):
    ns = pd.read_csv(TOY / "ns_error_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.65))
    ax = axes[0]
    colors = {10: "#1f77b4", 100: "#ff7f0e", 1000: "#d62728"}
    ks = sorted(ns["ns_steps"].unique())
    xpos = {k: i for i, k in enumerate(ks)}
    for m, ls in [(32, "-"), (128, "--")]:
        for kappa in (10, 100, 1000):
            sub = ns[(ns.m == m) & (ns.kappa == kappa)].sort_values("ns_steps")
            ax.errorbar([xpos[k] for k in sub["ns_steps"]], sub["ns_err_mean"], yerr=sub["ns_err_std"],
                        color=colors[kappa], linestyle=ls, marker="o" if m == 32 else "s",
                        markersize=3.5, linewidth=1.1, capsize=2,
                        label=f"m={m}, κ={kappa}")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Newton–Schulz 步数 k")
    ax.set_ylabel("平均相对 NS 误差")
    ax.set_title("(a) NS 近似误差（T = T_max）")
    ax.set_ylim(0, 1.02)
    ax.grid(True)
    ax.legend(handles=[plt.Line2D([], [], color=colors[k], marker="o", markersize=3.5,
                                  linewidth=1.1, label=f"κ = {k}") for k in (10, 100, 1000)],
              frameon=False, fontsize=8, loc="lower left")

    ax = axes[1]
    for method in ["muon_exact_nomom", "muon_exact", "muon_ns5", "muon_ns1"]:
        g = traj[(traj.m == 32) & (traj.kappa == 100) & (traj.method == method) & (traj["T"] == 6400)]
        out = g.groupby("t")["rms_last"].mean().reset_index().sort_values("t")
        st = MUON_STYLE[method]
        ax.plot(out["t"], out["rms_last"], color=st["color"], marker=st["marker"],
                linestyle=st["linestyle"], markersize=3.2, linewidth=1.1, label=st["label"])
    tt = np.array([1, 6400], float)
    ax.plot(tt, np.sqrt(2.0) / (32 * np.sqrt(tt)), **BOUND_STYLE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("迭代步数 t")
    ax.set_ylabel("更新 RMS")
    ax.set_title("(b) 更新 RMS（m = 32，κ = 100）")
    ax.grid(True, which="both")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=[0, 0.12, 1, 1], w_pad=1.2)
    fig.savefig(OUT / "fig6_toy_diagnostics.png")
    plt.close(fig)


# ---------------------------------------------------------------- 图 7
def fig7(main):
    logs = LLM / "logs"
    runs = [s for s in main if s["config"]["method"] == "muon_std"]
    series = {}
    for s in runs:
        ev = [e for e in read_log(logs / f"{s['run_id']}.jsonl") if e.get("type") == "step"]
        for key in ("update_rms_muon", "update_rms_sgd", "grad_norm", "grad_nuclear_mean", "max_attn_logit"):
            pts = [(e["tokens"] / 1e6, e[key]) for e in ev if e.get(key) is not None]
            if pts:
                series.setdefault(key, []).append(pts)
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35))
    panels = [
        (axes[0], ["update_rms_muon", "update_rms_sgd"], ["Muon 更新 RMS", "SGD 更新 RMS"], "(a) 更新 RMS"),
        (axes[1], ["grad_norm", "grad_nuclear_mean"], ["全局梯度 L2 范数", "梯度核范数（均值）"], "(b) 梯度范数"),
        (axes[2], ["max_attn_logit"], ["最大 attention logit"], "(c) 最大 attention logit"),
    ]
    for ax, keys, labels, title in panels:
        for key, lab in zip(keys, labels):
            curves = series.get(key, [])
            if not curves:
                continue
            xs = np.array([p[0] for p in curves[0]])
            ys = np.stack([np.interp(xs, [p[0] for p in c], [p[1] for p in c]) for c in curves])
            mean = ys.mean(0)
            std = ys.std(0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
            ax.plot(xs, mean, label=lab, linewidth=1.1)
            ax.fill_between(xs, mean - std, mean + std, alpha=0.15, lw=0)
        ax.set_xlabel("训练 token 数（M）")
        ax.set_title(title)
        ax.grid(True)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_yscale("log")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig7_diagnostics.png")
    plt.close(fig)


def main():
    main_runs = load_main()
    abl = load_ablation()
    traj = load_traj()
    fig2(main_runs)
    fig3(abl)
    fig4(abl)
    fig5(traj)
    fig6(traj)
    fig7(main_runs)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
