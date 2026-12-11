import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def configure_fonts() -> None:
    """尽量兼容中文字体，避免乱码或方块。"""
    plt.rcParams["axes.unicode_minus"] = False
    candidate_fonts = [
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    from matplotlib.font_manager import fontManager

    available = {f.name for f in fontManager.ttflist}
    chosen = [f for f in candidate_fonts if f in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen


def short_label(run_tag: str, mode: str) -> str:
    """将冗长的 run_tag 简化为易读的图例/坐标标签。"""
    parts = run_tag.split("_")
    # 兼容形如 disaggregated_pbs4_g8_maxnew128_mb512_accum2_pre1_gn1_bkt1
    flags = [p for p in parts if p.startswith(("pre", "gn", "bkt", "pbs", "maxnew"))]
    kv = {}
    for p in flags:
        for prefix in ("pbs", "maxnew", "pre", "gn", "bkt"):
            if p.startswith(prefix):
                kv[prefix] = p[len(prefix) :]
    prefix_mode = "colocate" if mode == "colocate" else "disagg"
    bkt = "bkt=1" if kv.get("bkt") == "1" else "bkt=0"
    pre_gn = f"pre={kv.get('pre','?')},gn={kv.get('gn','?')}"
    shape = f"pbs={kv.get('pbs','?')},new={kv.get('maxnew','?')}"
    return f"{prefix_mode}\n({shape}, {bkt}, {pre_gn})"


def load_runs_csv(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_representative_runs(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    针对同一 run_tag 可能多次运行或包含多张 phys_gpu 的情况：
    - 优先取最新一条记录（按文件顺序靠后者）
    - 若同一 run_tag 同时有 gpu=0 和 gpu=1，合并计算单步总耗时（各阶段耗时分别来自对应 GPU）
    """
    latest_by_tag_gpu: Dict[tuple, Dict[str, str]] = {}
    tag_order: List[str] = []

    for r in rows:
        tag = r["run_tag"]
        gpu = str(r.get("phys_gpu", "0"))
        if tag not in tag_order:
            tag_order.append(tag)
        latest_by_tag_gpu[(tag, gpu)] = r

    merged_list: List[Dict[str, str]] = []
    for tag in tag_order:
        r0 = latest_by_tag_gpu.get((tag, "0"))
        r1 = latest_by_tag_gpu.get((tag, "1"))
        base = r1 or r0
        if not base:
            continue

        def fval(rec, key):
            if not rec or rec.get(key, "") in ("", None):
                return 0.0
            try:
                return float(rec[key])
            except ValueError:
                return 0.0

        # 在 disaggregated 模式下：rollout 在 gpu0，train 在 gpu1；
        # 在 colocate 模式下：gpu0/gpu1 各自跑完整流程，取均值更稳健。
        mode = base.get("mode", "")
        if mode == "colocate" and r0 and r1:
            rollout_ms = 0.5 * (fval(r0, "rollout_ms") + fval(r1, "rollout_ms"))
            fwd_bwd_ms = 0.5 * (fval(r0, "train_fwd_bwd_ms") + fval(r1, "train_fwd_bwd_ms"))
            opt_ms = 0.5 * (fval(r0, "train_optimizer_ms") + fval(r1, "train_optimizer_ms"))
            sync_ms = 0.5 * (fval(r0, "lora_weight_sync_ms") + fval(r1, "lora_weight_sync_ms"))
            comm_ms = 0.5 * (fval(r0, "comm_sample_broadcast_ms") + fval(r1, "comm_sample_broadcast_ms"))
            peak_mem = max(fval(r0, "peak_mem_mb"), fval(r1, "peak_mem_mb"))
        else:
            rollout_ms = max(fval(r0, "rollout_ms"), fval(r1, "rollout_ms"))
            fwd_bwd_ms = max(fval(r0, "train_fwd_bwd_ms"), fval(r1, "train_fwd_bwd_ms"))
            opt_ms = max(fval(r0, "train_optimizer_ms"), fval(r1, "train_optimizer_ms"))
            sync_ms = max(fval(r0, "lora_weight_sync_ms"), fval(r1, "lora_weight_sync_ms"))
            comm_ms = max(fval(r0, "comm_sample_broadcast_ms"), fval(r1, "comm_sample_broadcast_ms"))
            peak_mem = max(fval(r0, "peak_mem_mb"), fval(r1, "peak_mem_mb"))

        merged_list.append(
            {
                "run_tag": tag,
                "mode": mode,
                "label": short_label(tag, mode),
                "throughput": fval(base, "throughput_steps_per_s"),
                "mean_step_s": fval(base, "mean_step_s"),
                "peak_mem_mb": peak_mem,
                "pad_ratio": fval(base, "pad_ratio"),
                "rollout_ms": rollout_ms,
                "train_fwd_bwd_ms": fwd_bwd_ms,
                "train_optimizer_ms": opt_ms,
                "lora_weight_sync_ms": sync_ms,
                "comm_sample_broadcast_ms": comm_ms,
            }
        )
    return merged_list


def plot_throughput_and_memory(runs: List[Dict], out_path: str) -> None:
    labels = [r["label"] for r in runs]
    tps = [r["throughput"] for r in runs]
    mems = [r["peak_mem_mb"] for r in runs]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    bars1 = ax1.bar(x, tps, color="#2563EB", width=0.55)
    ax1.set_title("End-to-End Throughput (steps/s)")
    ax1.set_ylabel("steps / s")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars1, tps):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(tps) * 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    bars2 = ax2.bar(x, mems, color="#0D9488", width=0.55)
    ax2.set_title("Peak GPU Memory Allocated (MB)")
    ax2.set_ylabel("Memory (MB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars2, mems):
        if v > 0:
            ax2.text(b.get_x() + b.get_width() / 2, v + max(mems) * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("GRPO Benchmark: Throughput & Peak Memory", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_stage_breakdown(runs: List[Dict], out_path: str) -> None:
    labels = [r["label"] for r in runs]
    x = np.arange(len(labels))

    stages = [
        ("rollout_ms", "Rollout (vLLM)", "#3B82F6"),
        ("comm_sample_broadcast_ms", "Sample Broadcast", "#F59E0B"),
        ("train_fwd_bwd_ms", "Train Fwd+Bwd", "#EF4444"),
        ("train_optimizer_ms", "Optimizer Step", "#8B5CF6"),
        ("lora_weight_sync_ms", "LoRA Sync", "#10B981"),
    ]

    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    bottom = np.zeros(len(runs))

    for key, name, color in stages:
        vals = np.array([r[key] / 1000.0 for r in runs])  # 转为秒便于和 mean_step_s 直观对照
        ax.bar(x, vals, bottom=bottom, width=0.55, label=name, color=color)
        bottom += vals

    ax.set_title("Per-Step Stage Latency Breakdown (Seconds)")
    ax.set_ylabel("Time per Step (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_step_trace(jsonl_path: str, out_path: str) -> None:
    if not os.path.exists(jsonl_path):
        return

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        return

    by_run = defaultdict(list)
    for rec in records:
        key = f"{rec.get('run_tag', 'run')} (gpu{rec.get('phys_gpu', '?')})"
        by_run[key].append(rec)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for key, items in list(by_run.items())[-6:]:  # 最多展示最近 6 组避免线条过于拥挤
        items = sorted(items, key=lambda d: d.get("step", 0))
        steps = [d.get("step", i + 1) for i, d in enumerate(items)]
        times = [d.get("step_time_s", 0.0) for d in items]
        pads = [d.get("pad_ratio", 0.0) * 100.0 for d in items]
        short_k = key[:36] + ("..." if len(key) > 36 else "")
        ax1.plot(steps, times, marker="o", label=short_k)
        ax2.plot(steps, pads, marker="s", label=short_k)

    ax1.set_title("Step Time per Step (excluding warmup step 0)")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Step Time (s)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5)

    ax2.set_title("Padding Ratio per Step (%)")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Pad Ratio (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GRPO benchmark results from CSV and JSONL.")
    parser.add_argument("--results-dir", type=str, default="./benchmark_results")
    parser.add_argument("--output-dir", type=str, default="./benchmark_results/plots")
    args = parser.parse_args()

    configure_fonts()
    os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.results_dir, "all_runs.csv")
    jsonl_path = os.path.join(args.results_dir, "step_details.jsonl")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"未找到 {csv_path}，请先运行压测脚本生成结果。")

    rows = load_runs_csv(csv_path)
    runs = pick_representative_runs(rows)

    plot_throughput_and_memory(runs, os.path.join(args.output_dir, "grpo_throughput_memory.png"))
    plot_stage_breakdown(runs, os.path.join(args.output_dir, "grpo_stage_breakdown.png"))
    plot_step_trace(jsonl_path, os.path.join(args.output_dir, "grpo_step_trace.png"))
    print(f"图表已生成至: {args.output_dir}")


if __name__ == "__main__":
    main()