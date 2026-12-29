"""Analysis: tables 4-5 and figures 2, 3, 4, 6 from experiment-2 results.

Usage:
    python analyze.py [--results-dir results]
Outputs:
    results/tables.md
    results/tuning_trials.md
    results/figures/fig2_val_loss.png
    results/figures/fig3_ns_lr_heatmap.png
    results/figures/fig4_ablations.png
    results/figures/fig6_diagnostics.png
(Figure 5, the toy log-log plot, lives in ../toy_experiment/results/figures/.)
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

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


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def read_log(path):
    events = []
    p = Path(path)
    if not p.exists():
        return events
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    return events


def last_non_null(events, key, kind="step"):
    val = None
    for ev in events:
        if ev.get("type") == kind and ev.get(key) is not None:
            val = ev.get(key)
    return val


def max_non_null(events, key, kind="step"):
    vals = [ev.get(key) for ev in events if ev.get("type") == kind and isinstance(ev.get(key), (int, float))]
    return max(vals) if vals else None


def mean_std(vals):
    vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not vals:
        return None, None, 0
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s, len(vals)


def fmt_pm(m, s):
    if m is None:
        return "—"
    if s and s > 0:
        return f"{m:.4f} ± {s:.4f}"
    return f"{m:.4f}"


def tokens_to_target(evals, target):
    ev = sorted([e for e in evals if e.get("val_loss") is not None], key=lambda e: e["tokens"])
    if not ev:
        return None
    if ev[0]["val_loss"] <= target:
        return 0.0
    for a, b in zip(ev[:-1], ev[1:]):
        if a["val_loss"] > target >= b["val_loss"]:
            frac = (a["val_loss"] - target) / max(a["val_loss"] - b["val_loss"], 1e-12)
            return a["tokens"] + frac * (b["tokens"] - a["tokens"])
    return None


def collect(results_dir):
    summ_dir = Path(results_dir) / "summaries"
    summaries = []
    if summ_dir.exists():
        for p in sorted(summ_dir.glob("*.json")):
            s = load_json(p)
            if s:
                summaries.append(s)
    return summaries


def table_config_and_main(summaries, results_dir):
    main = [s for s in summaries if s.get("group") == "main" and s.get("status") == "ok"]
    logs_dir = Path(results_dir) / "logs"
    lines = []
    lines.append("## 表 4 实验配置与超参数\n")
    if main:
        mcfg = main[0]["config"]["model"]
        total_params = main[0].get("total_params")
        lines.append(
            f"模型：GPT-2 风格 decoder-only，d={mcfg['n_embd']}，{mcfg['n_layer']} 层，"
            f"{mcfg['n_head']} 头，上下文 {mcfg['n_positions']}，词表 {mcfg['vocab_size']}，"
            f"绑定嵌入，参数量 {total_params:,}。所有方法共用同一模型、同一固定数据顺序"
            f"（TinyStories，16k 字节级 BPE）与同一主预算（0.2B tokens，batch 262,144 tokens）。"
            f"每组 12 次随机搜索（代理预算 20M tokens，种子 0）选出最优配置，再以 3 个种子"
            f"（0,1,2）运行主实验。\n"
        )
        lines.append("| 方法 | 种子数 | lr_Muon | lr_SGD | wd | 动量 μ | NS 步数 | RMS 缩放 | batch tokens | 训练 tokens |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for method in METHOD_ORDER:
            runs = [s for s in main if s["config"]["method"] == method]
            if not runs:
                continue
            c = runs[0]["config"]
            oi = runs[0].get("opt_info", {})
            seeds = sorted(s["config"]["seed"] for s in runs)
            lines.append(
                f"| {SHORT.get(method, method)} | {len(runs)} ({','.join(map(str, seeds))}) | "
                f"{oi.get('lr_muon_effective', c.get('lr_muon', 0)):.4g} | {c.get('lr_sgd', 0):.4g} | "
                f"{oi.get('wd_effective', c.get('wd', 0)):.4g} | {c.get('momentum', 0):.3g} | "
                f"{oi.get('ns_steps_effective', c.get('ns_steps', 0))} | {c.get('rms_scale', 0):.3g} | "
                f"{c.get('batch_tokens', 0):,} | {runs[0].get('tokens', 0):,} |"
            )
        lines.append("")
        lines.append("注：更新 RMS 缩放约定 γ = rms_scale × √max(m,n)，rms_scale=0.2 即 Moonlight/GLM-4.5 的“更新 RMS=0.2”约定；"
                     "非 Muon 参数（嵌入、输出头、LayerNorm、bias）使用动量 SGD（动量固定 0.9，学习率 lr_SGD 随组调参）；"
                     "仅动量 SGD 基线对全部参数使用同一 lr 与动量。权重衰减只作用于 Muon 参数。\n")

        # Table 5
        lines.append("## 表 5 主结果（3 种子均值 ± 标准差）\n")
        sgd_runs = [s for s in main if s["config"]["method"] == "sgd" and s.get("final_val_loss") is not None]
        target = float(np.mean([s["final_val_loss"] for s in sgd_runs])) if sgd_runs else None
        if target is not None:
            lines.append(f"目标损失取“仅动量 SGD”基线的最终验证损失均值：{target:.4f}。"
                         f"“达目标损失 token 数”由验证曲线线性插值得到，未达到则记为“未达到”。\n")
        lines.append("| 方法 | 最终验证损失 | 达目标损失 token 数 | 吞吐 (tokens/s) | 峰值显存 (MB) | 更新 RMS (Muon / SGD) | 梯度核范数（末次抽样均值） | 最大 attention logit |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for method in METHOD_ORDER:
            runs = [s for s in main if s["config"]["method"] == method]
            if not runs:
                continue
            losses = [s.get("final_val_loss") for s in runs]
            m, sd, n = mean_std(losses)
            toks = []
            if target is not None:
                for s in runs:
                    t = tokens_to_target(s.get("evals", []), target)
                    if t is not None:
                        toks.append(t)
            tm, tsd, tn = mean_std(toks) if toks else (None, None, 0)
            tok_str = "—"
            if target is not None:
                if tm is None:
                    tok_str = "未达到"
                else:
                    tok_str = f"{tm/1e6:.1f}M ± {tsd/1e6:.1f}M" if tsd > 0 else f"{tm/1e6:.1f}M"
                    if tn < len(runs):
                        tok_str += f"（{tn}/{len(runs)} 达到）"
            thr, thrsd, _ = mean_std([s.get("throughput_train") for s in runs])
            mem, memsd, _ = mean_std([s.get("peak_mem_allocated_mb") for s in runs])
            urm, urm_max, urs = [], [], []
            gnucs, attns = [], []
            for s in runs:
                ev = read_log(logs_dir / f"{s['run_id']}.jsonl")
                urm.append(last_non_null(ev, "update_rms_muon"))
                urs.append(last_non_null(ev, "update_rms_sgd"))
                g = last_non_null(ev, "grad_nuclear_mean")
                if g is not None:
                    gnucs.append(g)
                a = max_non_null(ev, "max_attn_logit")
                if a is not None:
                    attns.append(a)
            m1, _, _ = mean_std(urm)
            m2, _, _ = mean_std(urs)
            g_mean, _, _ = mean_std(gnucs)
            a_max, _, _ = mean_std(attns)
            lines.append(
                f"| {SHORT.get(method, method)} | {fmt_pm(m, sd)} | {tok_str} | "
                f"{'—' if thr is None else f'{thr:,.0f}' + (f' ± {thrsd:,.0f}' if thrsd else '')} | "
                f"{'—' if mem is None else f'{mem:,.0f}' + (f' ± {memsd:,.0f}' if memsd else '')} | "
                f"{'—' if m1 is None else f'{m1:.4g}'} / {'—' if m2 is None else f'{m2:.4g}'} | "
                f"{'—' if g_mean is None else f'{g_mean:.3f}'} | "
                f"{'—' if a_max is None else f'{a_max:.2f}'} |"
            )
        lines.append("")
        lines.append("注：吞吐按训练循环墙钟时间（不含验证评估）计；峰值显存为 PyTorch 分配器峰值；"
                     "更新 RMS 取最后一步；梯度核范数每 50 步抽样一次，表中为末次抽样值（隐藏层 2D 权重梯度核范数的均值）；"
                     "最大 attention logit 每 50 步在固定诊断 batch 上记录一次，表中为全程最大值。"
                     "各方法共用同一模型与 batch，前向/反向计算量近似与 token 数成正比（约 6ND FLOPs，N≈10.79M），"
                     "Muon 的 Newton–Schulz 迭代开销不随 token 线性增长，体现在 wall-clock 曲线与吞吐中。\n")
        unstable = []
        for method in METHOD_ORDER:
            runs = [s for s in main if s["config"]["method"] == method]
            if not runs:
                continue
            bad = [s for s in runs if s.get("final_val_loss") is not None
                   and s.get("best_val_loss") is not None
                   and s["final_val_loss"] > 2.0 * max(s["best_val_loss"], 1.0)]
            if bad:
                detail = "、".join(
                    f"种子 {s['config']['seed']}: 最终 {s['final_val_loss']:.2f} / 最佳 {s['best_val_loss']:.2f}"
                    for s in sorted(runs, key=lambda r: r["config"]["seed"]))
                unstable.append(f"{SHORT.get(method, method)}（{detail}）")
        if unstable:
            lines.append("稳定性注：以下方法出现有限值下的后期失稳（训练状态仍为 ok，即未出现 NaN/Inf，但最终验证损失远高于训练过程最优值），"
                         "其最终损失的均值与标准差受失稳种子主导，解读时应结合逐种子结果与最佳值："
                         + "；".join(unstable) + "。\n")
        lines.append("诊断注：最大 attention logit 由诊断前向显式计算得到，模型未使用 QK-Norm 或 logit 上限；"
                     "高学习率的 Muon 组 logits 随训练持续增大，无 wd 组达到 10^5–10^6 量级，与其后期失稳一致。\n")
    else:
        lines.append("（尚无主实验结果。）\n")

    # tuning summary
    sel = load_json(Path(results_dir) / "tuning_selected.json")
    if sel:
        lines.append("## 调参搜索结果（每组 12 次随机搜索，代理预算 20M tokens，种子 0）\n")
        lines.append("| 方法 | 最优验证损失 | 中位数 | 最小 | 最大 | 成功/发散/错误/缺失 | 最优超参 |")
        lines.append("|---|---|---|---|---|---|---|")
        for method in METHOD_ORDER:
            e = sel.get(method)
            if not e:
                continue
            lines.append(
                f"| {SHORT.get(method, method)} | {e.get('best_val_loss', float('nan')):.4f} | "
                f"{e.get('median_val_loss', float('nan')):.4f} | {e.get('min_val_loss', float('nan')):.4f} | "
                f"{e.get('max_val_loss', float('nan')):.4f} | "
                f"{e.get('n_ok', 0)}/{e.get('n_diverged', 0)}/{e.get('n_error', 0)}/{e.get('n_missing', 0)} | "
                f"{json.dumps(e.get('best', {}), ensure_ascii=False)} |"
            )
        lines.append("")
        lines.append("完整 12 次搜索记录见 `results/tuning_trials.md`。\n")
    return "\n".join(lines)


def write_tuning_trials(selected, out_path):
    if not selected:
        return
    lines = ["# 调参搜索完整记录\n",
             "每组方法 12 次随机搜索，代理预算 20M tokens，种子 0，按最终验证损失排序。\n"]
    for method in METHOD_ORDER:
        e = selected.get(method)
        if not e:
            continue
        lines.append(f"## {SHORT.get(method, method)}（{method}）\n")
        lines.append("| 排名 | run_id | 状态 | 验证损失 | 超参 |")
        lines.append("|---|---|---|---|---|")
        rows = sorted(e.get("trials", []), key=lambda r: (r.get("val_loss") is None, r.get("val_loss") or 1e9))
        for i, r in enumerate(rows, 1):
            vl = r.get("val_loss")
            lines.append(f"| {i} | {r['run_id']} | {r['status']} | "
                         f"{'—' if vl is None else f'{vl:.4f}'} | {json.dumps(r.get('params', {}), ensure_ascii=False)} |")
        lines.append("")
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


def fig2_val_loss(main, out_path):
    if not main:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method in METHOD_ORDER:
        runs = [s for s in main if s["config"]["method"] == method and s.get("evals")]
        if not runs:
            continue
        # left: vs tokens
        curves = []
        for s in runs:
            ev = sorted([e for e in s["evals"] if e.get("val_loss") is not None], key=lambda e: e["tokens"])
            curves.append((np.array([e["tokens"] for e in ev], dtype=float) / 1e6,
                           np.array([e["val_loss"] for e in ev], dtype=float)))
        xs = curves[0][0]
        ys = np.stack([np.interp(xs, x, y) for x, y in curves])
        mean = ys.mean(axis=0)
        std = ys.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
        axes[0].plot(xs, mean, color=COLORS[method], label=SHORT[method], lw=1.8)
        axes[0].fill_between(xs, np.maximum(mean - std, mean * 0.5), mean + std, color=COLORS[method], alpha=0.15)
        # right: vs wall-clock (train time)
        tcurves = []
        for s in runs:
            ev = sorted([e for e in s["evals"] if e.get("val_loss") is not None], key=lambda e: e["train_time"])
            tcurves.append((np.array([e["train_time"] for e in ev], dtype=float) / 60.0,
                            np.array([e["val_loss"] for e in ev], dtype=float)))
        tmax = min(tc[0][-1] for tc in tcurves)
        tg = np.linspace(0, tmax, 200)
        ty = np.stack([np.interp(tg, t, y) for t, y in tcurves])
        tmean = ty.mean(axis=0)
        tstd = ty.std(axis=0, ddof=1) if len(tcurves) > 1 else np.zeros_like(tmean)
        axes[1].plot(tg, tmean, color=COLORS[method], label=SHORT[method], lw=1.8)
        axes[1].fill_between(tg, np.maximum(tmean - tstd, tmean * 0.5), tmean + tstd, color=COLORS[method], alpha=0.15)
    axes[0].set_xlabel("训练 token 数 (M)")
    axes[0].set_ylabel("验证损失（对数坐标）")
    axes[0].set_title("验证损失随 token 数变化")
    axes[1].set_xlabel("训练墙钟时间 (分钟，不含评估)")
    axes[1].set_ylabel("验证损失（对数坐标）")
    axes[1].set_title("验证损失随墙钟时间变化")
    for ax in axes:
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def collect_ablation(summaries):
    abl = [s for s in summaries if s.get("group") == "ablation"]
    heat = {}
    for s in abl:
        rid = s.get("run_id", "")
        if rid.startswith("abl_nslr_") and s.get("status") == "ok" and s.get("final_val_loss") is not None:
            c = s["config"]
            heat[(int(c["ns_steps"]), float(c["lr_muon"]))] = s["final_val_loss"]
    def by_prefix(prefix):
        out = []
        for s in abl:
            if s.get("run_id", "").startswith(prefix) and s.get("status") == "ok" and s.get("final_val_loss") is not None:
                out.append(s)
        return out
    return heat, by_prefix


def fig3_heatmap(heat, by_prefix, out_path):
    if not heat:
        return
    nss = sorted(set(k[0] for k in heat))
    lrs = sorted(set(k[1] for k in heat))
    mat = np.full((len(nss), len(lrs)), np.nan)
    for i, ns in enumerate(nss):
        for j, lr in enumerate(lrs):
            mat[i, j] = heat.get((ns, lr), np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    vmin, vmax = np.nanmin(mat), np.nanmax(mat)
    im = ax.imshow(mat, aspect="auto", cmap="viridis_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{lr:.4g}" for lr in lrs], rotation=30, fontsize=8)
    ax.set_yticks(range(len(nss)))
    ax.set_yticklabels([str(n) for n in nss])
    ax.set_xlabel("学习率 lr_Muon")
    ax.set_ylabel("Newton–Schulz 步数")
    ax.set_title("NS 步数 × 学习率（最终验证损失）")
    for i in range(len(nss)):
        for j in range(len(lrs)):
            if not np.isnan(mat[i, j]):
                best = mat[i, j] == np.nanmin(mat[i])
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] < (vmin + vmax) / 2 else "black",
                        fontweight="bold" if best else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # right: momentum sensitivity at best lr per NS
    ax2 = axes[1]
    nm = by_prefix("abl_nsmom_")
    if nm:
        mom_runs = {}
        for s in nm:
            c = s["config"]
            mom_runs.setdefault(int(c["ns_steps"]), {})[float(c["momentum"])] = s["final_val_loss"]
        # add 0.95 from heatmap at best lr
        for ns in sorted(mom_runs):
            best_lr = min([(v, lr) for (n, lr), v in heat.items() if n == ns])[1]
            if (ns, best_lr) in heat:
                mom_runs[ns].setdefault(0.95, heat[(ns, best_lr)])
            ms = sorted(mom_runs[ns])
            ax2.plot(ms, [mom_runs[ns][m] for m in ms], marker="o", label=f"NS={ns}")
        ax2.set_xlabel("动量 μ")
        ax2.set_ylabel("最终验证损失")
        ax2.set_title("各 NS 最优 lr 下动量敏感性")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "尚无 NS×动量数据", ha="center", va="center", transform=ax2.transAxes)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig4_ablations(heat, by_prefix, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))

    def plot_cat(ax, runs, key, title, xlabel, logx=False):
        if not runs:
            ax.text(0.5, 0.5, "尚无数据", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return
        pts = sorted([(float(s["config"][key]), s["final_val_loss"]) for s in runs])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", color="#1f77b4")
        for x, y in pts:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("最终验证损失")
        ax.set_title(title)
        ax.grid(alpha=0.3)

    plot_cat(axes[0, 0], by_prefix("abl_wd_"), "wd", "权重衰减", "权重衰减系数 wd")
    # NS steps: best val loss per NS from heatmap
    if heat:
        nss = sorted(set(k[0] for k in heat))
        best = [min(v for (n, lr), v in heat.items() if n == ns) for ns in nss]
        axes[0, 1].plot(nss, best, marker="o", color="#2ca02c")
        for x, y in zip(nss, best):
            axes[0, 1].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=8)
        axes[0, 1].set_xlabel("Newton–Schulz 步数")
        axes[0, 1].set_ylabel("最终验证损失（各 NS 最优 lr）")
        axes[0, 1].set_title("NS 步数")
        axes[0, 1].set_xticks(nss)
        axes[0, 1].grid(alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, "尚无数据", ha="center", va="center", transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("NS 步数")
    plot_cat(axes[1, 0], by_prefix("abl_rms_"), "rms_scale", "更新 RMS 缩放", "rms_scale")
    plot_cat(axes[1, 1], by_prefix("abl_batch_"), "batch_tokens", "batch size", "每步 token 数", logx=True)
    fig.suptitle("消融对比（单种子，短预算）")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig6_diagnostics(main, logs_dir, out_path):
    if not main:
        return
    methods = [m for m in METHOD_ORDER if any(s["config"]["method"] == m for s in main)]
    target_method = "muon_std" if "muon_std" in methods else methods[0]
    runs = [s for s in main if s["config"]["method"] == target_method]
    series = {}
    for s in runs:
        ev = [e for e in read_log(Path(logs_dir) / f"{s['run_id']}.jsonl") if e.get("type") == "step"]
        if not ev:
            continue
        for key in ("update_rms_muon", "update_rms_sgd", "grad_norm", "grad_nuclear_mean", "max_attn_logit"):
            pts = [(e["tokens"] / 1e6, e[key]) for e in ev if e.get(key) is not None]
            if pts:
                series.setdefault(key, []).append(pts)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    panels = [
        (axes[0], ["update_rms_muon", "update_rms_sgd"], ["Muon 更新 RMS", "SGD 更新 RMS"], "更新 RMS"),
        (axes[1], ["grad_norm", "grad_nuclear_mean"], ["全局梯度范数 (L2)", "梯度核范数（均值）"], "梯度范数"),
        (axes[2], ["max_attn_logit"], ["最大 attention logit"], "最大 attention logit"),
    ]
    for ax, keys, labels, title in panels:
        for key, lab in zip(keys, labels):
            curves = series.get(key, [])
            if not curves:
                continue
            xs = np.array([p[0] for p in curves[0]])
            ys = np.stack([np.interp(xs, [p[0] for p in c], [p[1] for p in c]) for c in curves])
            mean = ys.mean(axis=0)
            std = ys.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
            ax.plot(xs, mean, label=lab, lw=1.6)
            ax.fill_between(xs, mean - std, mean + std, alpha=0.15)
        ax.set_xlabel("训练 token 数 (M)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_yscale("log")
    fig.suptitle(f"训练诊断（{SHORT.get(target_method, target_method)}，3 种子均值 ± 标准差）")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(BASE / "results"))
    a = p.parse_args()
    results_dir = Path(a.results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries = collect(results_dir)
    main_runs = [s for s in summaries if s.get("group") == "main" and s.get("status") == "ok"]
    logs_dir = results_dir / "logs"

    tables = table_config_and_main(summaries, results_dir)
    (results_dir / "tables.md").write_text(tables, encoding="utf-8")
    write_tuning_trials(load_json(results_dir / "tuning_selected.json", {}),
                        results_dir / "tuning_trials.md")

    if main_runs:
        fig2_val_loss(main_runs, fig_dir / "fig2_val_loss.png")
        fig6_diagnostics(main_runs, logs_dir, fig_dir / "fig6_diagnostics.png")
    heat, by_prefix = collect_ablation(summaries)
    if heat:
        fig3_heatmap(heat, by_prefix, fig_dir / "fig3_ns_lr_heatmap.png")
    if heat or any(s.get("group") == "ablation" for s in summaries):
        fig4_ablations(heat, by_prefix, fig_dir / "fig4_ablations.png")

    print(f"[analyze] summaries={len(summaries)} main_ok={len(main_runs)} "
          f"heatmap_cells={len(heat)} -> {results_dir}", flush=True)


if __name__ == "__main__":
    main()
