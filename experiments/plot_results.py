#!/usr/bin/env python3
"""Generate publication-quality ACL-style vector & raster figures from benchmark JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.6,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_domain_speedup(q3_greedy: dict, fig_dir: Path) -> None:
    """Fig 1: End-to-end speedup and committed tokens/pass across 3 task domains (Qwen3-8B, K=5)."""
    domains = ["writing", "code", "summarization"]
    domain_labels = ["Open Writing", "Code Refactoring", "Summarization"]

    variants = [
        ("vanilla", "Vanilla (Baseline)", "#6c757d"),
        ("prompt_lookup_k5", "Prompt Lookup (0B)", "#f4a261"),
        ("qwen3_0.6b_k5", "Qwen3-0.6B Draft", "#2a9d8f"),
        ("qwen3_1.7b_k5", "Qwen3-1.7B Draft", "#264653"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9))
    x = np.arange(len(domains))
    width = 0.205

    for i, (key, label, color) in enumerate(variants):
        speedups = [q3_greedy[key]["by_domain"][d]["speedup_vs_vanilla"] for d in domains]
        offset = (i - 1.5) * width
        bars = ax1.bar(x + offset, speedups, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, speedups):
            if key != "vanilla":
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.03,
                    f"{val:.2f}×",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                )

    ax1.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(domain_labels)
    ax1.set_ylabel("Wall-Clock Speedup vs. Vanilla (×)")
    ax1.set_title("(a) End-to-End Speedup by Task Domain (Qwen3-8B)")
    ax1.set_ylim(0, 2.30)
    ax1.legend(loc="upper left", frameon=True)

    draft_variants = variants[1:]
    width2 = 0.24
    for i, (key, label, color) in enumerate(draft_variants):
        tpps = [q3_greedy[key]["by_domain"][d]["tokens_per_target_pass"] for d in domains]
        offset = (i - 1.0) * width2
        bars = ax2.bar(x + offset, tpps, width2, label=label, color=color, edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, tpps):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.06,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax2.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(domain_labels)
    ax2.set_ylabel("Committed Tokens / Target Forward Pass")
    ax2.set_title("(b) Step Efficiency by Task Domain (Max = K+1 = 6)")
    ax2.set_ylim(0, 5.6)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_domain_speedup.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_k(ablation_k: dict, fig_dir: Path) -> None:
    """Fig 2: Draft length K sweep — Speedup and Mean Tokens per Target Forward Pass."""
    sweeps = ablation_k["sweeps"]
    series = [
        ("qwen3_0.6b", "Qwen3-0.6B Draft", "#2a9d8f", "o"),
        ("qwen3_1.7b", "Qwen3-1.7B Draft", "#264653", "s"),
        ("prompt_lookup", "Prompt Lookup (0B)", "#e76f51", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.7))
    for key, label, color, marker in series:
        pts = sweeps[key]
        ks = [p["k"] for p in pts]
        sp = [p["speedup_vs_vanilla"] for p in pts]
        tpp = [p["tokens_per_target_pass"] for p in pts]
        ax1.plot(ks, sp, marker=marker, linewidth=2.0, markersize=6, color=color, label=label)
        ax2.plot(ks, tpp, marker=marker, linewidth=2.0, markersize=6, color=color, label=label)

    ax1.axhline(1.0, color="#6c757d", linestyle=":", linewidth=1.0, label="Vanilla (1.0×)")
    ax1.set_xlabel("Speculative Draft Horizon K")
    ax1.set_ylabel("End-to-End Speedup (×)")
    ax1.set_title("(a) Speedup vs. Draft Length K (Qwen3-8B)")
    ax1.set_xticks([1, 2, 3, 4, 5, 6, 8])
    ax1.legend(frameon=True)

    ax2.set_xlabel("Speculative Draft Horizon K")
    ax2.set_ylabel("Committed Tokens / Target Pass")
    ax2.set_title("(b) Step Efficiency vs. Draft Length K")
    ax2.set_xticks([1, 2, 3, 4, 5, 6, 8])
    ax2.legend(frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_ablation_k.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_temp(ablation_temp: dict, fig_dir: Path) -> None:
    """Fig 3: Sampling temperature sensitivity (Speedup & Step Efficiency)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    series = [
        ("qwen3_0.6b_k5", "Qwen3-0.6B (K=5)", "#2a9d8f", "o"),
        ("qwen3_1.7b_k5", "Qwen3-1.7B (K=5)", "#264653", "s"),
    ]
    for key, label, color, marker in series:
        pts = ablation_temp[key]
        ts = [p["temperature"] for p in pts]
        sp = [p["speedup_vs_vanilla"] for p in pts]
        tpp = [p["tokens_per_target_pass"] for p in pts]
        ax1.plot(ts, sp, marker=marker, linewidth=2.0, markersize=6, color=color, label=label)
        ax2.plot(ts, tpp, marker=marker, linewidth=2.0, markersize=6, color=color, label=label)

    ax1.axhline(1.0, color="#6c757d", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Sampling Temperature T")
    ax1.set_ylabel("Wall-Clock Speedup (×)")
    ax1.set_title("(a) Speedup vs. Sampling Temperature")
    ax1.legend(frameon=True)

    ax2.set_xlabel("Sampling Temperature T")
    ax2.set_ylabel("Committed Tokens / Target Pass")
    ax2.set_title("(b) Step Efficiency vs. Sampling Temperature")
    ax2.legend(frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_ablation_temperature.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_kl_convergence(kl_data: dict, fig_dir: Path) -> None:
    """Fig 4: Monte Carlo empirical KL divergence convergence proving lossless output distribution."""
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    series = [
        ("lossless_small_lm", "Lossless Residual Resampling (Small-LM Draft)", "#2a9d8f", "o", "-"),
        ("lossless_prompt_lookup", "Lossless Point-Mass Residual (Prompt Lookup)", "#264653", "s", "-"),
        ("naive_biased_resample", "Naive Resampling from p(x) (Biased Control)", "#d62828", "x", "--"),
    ]
    for key, label, color, marker, ls in series:
        pts = kl_data[key]
        ns = [p["trials"] for p in pts]
        kls = [max(p["kl_divergence"], 1e-6) for p in pts]
        ax.plot(ns, kls, marker=marker, linestyle=ls, linewidth=2.0, markersize=6, color=color, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Monte Carlo Sample Count N (log scale)")
    ax.set_ylabel(r"Empirical $\mathrm{KL}(\hat{P}_{\mathrm{spec}} \,\|\, P_{\mathrm{target}})$")
    ax.set_title("Analytical Proof of Distribution Losslessness (2-Step Joint Vocab)")
    ax.legend(frameon=True, loc="lower left")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_lossless_kl_convergence.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_eager_vs_cudagraph(eager_q3: dict, compiled_q3: dict, fig_dir: Path, results_dir: Path | None = None) -> None:
    """Fig 5 (Report Fig 4): 3-panel dual-platform host-dispatch diagnosis & cross-platform speedup parity."""
    rdir = results_dir or fig_dir.parent
    npu_base_p = rdir / "npu_qwen25_7b_full30_baseline.json"
    npu_tq2_p = rdir / "npu_qwen25_7b_full30_tq2.json"
    npu_g_all_p = rdir / "npu_qwen25_7b_graph_allshapes.json"
    npu_g_640_p = rdir / "npu_qwen25_7b_graph_640.json"
    comp_p = rdir / "compiled_cuda_graph_benchmark.json"

    has_npu = all(p.exists() for p in (npu_base_p, npu_tq2_p, npu_g_all_p, npu_g_640_p, comp_p))
    if not has_npu:
        # Fallback 2-panel H200 plot
        methods = [
            ("vanilla", "Vanilla\nQwen3-8B"),
            ("prompt_lookup_k5", "Lookup\n(0B)"),
            ("qwen3_0.6b_k5", "0.6B\n(28L)"),
            ("qwen3_1.7b_k5", "1.7B\n(28L)"),
        ]
        x = np.arange(len(methods))
        width = 0.34
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))
        e_tps = [eager_q3[m]["overall"]["aggregate_tokens_per_sec"] for m, _ in methods]
        c_tps = [compiled_q3[m]["overall"]["aggregate_tokens_per_sec"] for m, _ in methods]
        ax1.bar(x - width / 2, e_tps, width, label="Eager DynamicCache", color="#adb5bd")
        ax1.bar(x + width / 2, c_tps, width, label="StaticCache + CUDA Graph", color="#0f766e")
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in methods])
        ax1.set_title("(a) Absolute Throughput on NVIDIA H200")
        ax1.legend(frameon=True, loc="upper left")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"fig5_eager_vs_cudagraph.{ext}", bbox_inches="tight")
        plt.close(fig)
        return

    nb = json.loads(npu_base_p.read_text(encoding="utf-8"))["qwen25_7b_npu_baseline"]
    nt = json.loads(npu_tq2_p.read_text(encoding="utf-8"))["qwen25_7b_npu_tq2"]
    nga = json.loads(npu_g_all_p.read_text(encoding="utf-8"))["qwen25_7b_instruct_npu"]
    ng6 = json.loads(npu_g_640_p.read_text(encoding="utf-8"))["qwen25_7b_instruct_npu"]
    q25_cuda = json.loads(comp_p.read_text(encoding="utf-8"))["qwen25_7b_compiled_greedy"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.25))

    # Panel (a): NVIDIA H200 (Qwen3-8B) Eager vs CUDA Graph
    m_h200 = [
        ("vanilla", "Vanilla"),
        ("prompt_lookup_k5", "Lookup"),
        ("qwen3_0.6b_k5", "0.6B"),
        ("qwen3_1.7b_k5", "1.7B"),
    ]
    x1 = np.arange(len(m_h200))
    w1 = 0.35
    e_tps = [eager_q3[m]["overall"]["aggregate_tokens_per_sec"] for m, _ in m_h200]
    c_tps = [compiled_q3[m]["overall"]["aggregate_tokens_per_sec"] for m, _ in m_h200]
    b1 = ax1.bar(x1 - w1 / 2, e_tps, w1, label="Eager DynamicCache", color="#adb5bd", edgecolor="white")
    b2 = ax1.bar(x1 + w1 / 2, c_tps, w1, label="Static + CUDA Graph", color="#0f766e", edgecolor="white")
    for b, v in zip(b1, e_tps):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{v:.0f}", ha="center", fontsize=6.8)
    for b, v in zip(b2, c_tps):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{v:.0f}", ha="center", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in m_h200])
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_title("(a) H200: Eager vs. CUDA Graph")
    ax1.set_ylim(0, 198)
    ax1.legend(frameon=True, loc="upper left", fontsize=7.4)

    # Panel (b): Ascend 910B2 (Qwen2.5-7B) Stock Eager -> TASK_QUEUE=2 -> NPU Graph
    x2 = np.arange(3)
    w2 = 0.25
    npu_e = [
        nb["vanilla"]["overall"]["aggregate_tokens_per_sec"],
        nb["prompt_lookup_k5"]["overall"]["aggregate_tokens_per_sec"],
        nb["small_lm_k5"]["overall"]["aggregate_tokens_per_sec"],
    ]
    npu_t = [
        nt["vanilla"]["overall"]["aggregate_tokens_per_sec"],
        nt["prompt_lookup_k10_ng6"]["overall"]["aggregate_tokens_per_sec"],
        nt["small_lm_k2"]["overall"]["aggregate_tokens_per_sec"],
    ]
    npu_g = [
        ng6["vanilla"]["overall"]["aggregate_tokens_per_sec"],
        ng6["prompt_lookup_k16_ng6"]["overall"]["aggregate_tokens_per_sec"],
        nga["small_lm_k5"]["overall"]["aggregate_tokens_per_sec"],
    ]
    nb1 = ax2.bar(x2 - w2, npu_e, w2, label="Stock Eager", color="#adb5bd", edgecolor="white")
    nb2 = ax2.bar(x2, npu_t, w2, label="Eager + TQ=2", color="#f4a261", edgecolor="white")
    nb3 = ax2.bar(x2 + w2, npu_g, w2, label="Static + NPU Graph", color="#1d4ed8", edgecolor="white")
    for bars, vals, bold in [(nb1, npu_e, False), (nb2, npu_t, False), (nb3, npu_g, True)]:
        for b, v in zip(bars, vals):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.4,
                f"{v:.1f}",
                ha="center",
                fontsize=6.4,
                fontweight="bold" if bold else "normal",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Vanilla", "Lookup", "0.5B Draft"])
    ax2.set_ylabel("Throughput (tokens/s)")
    ax2.set_title("(b) Ascend 910B2: Graph Rescue")
    ax2.set_ylim(0, 86)
    ax2.legend(frameon=True, loc="upper left", fontsize=7.4)

    # Panel (c): Cross-Platform Relative Speedup Parity (Qwen2.5-7B: H200 vs Ascend 910B2)
    cats = ["Lookup\n(Mean)", "0.5B\n(Mean)", "Lookup\n(Code)", "0.5B\n(Code)"]
    h200_sp = [
        q25_cuda["prompt_lookup_k5"]["overall"]["mean_prompt_speedup"],
        q25_cuda["qwen25_0.5b_k5"]["overall"]["mean_prompt_speedup"],
        q25_cuda["prompt_lookup_k5"]["by_domain"]["code"]["speedup_vs_vanilla"],
        q25_cuda["qwen25_0.5b_k5"]["by_domain"]["code"]["speedup_vs_vanilla"],
    ]
    asc_sp = [
        ng6["prompt_lookup_k16_ng6"]["overall"]["mean_prompt_speedup"],
        nga["small_lm_k5"]["overall"]["mean_prompt_speedup"],
        ng6["prompt_lookup_k16_ng6"]["by_domain"]["code"]["speedup_vs_vanilla"],
        nga["small_lm_k5"]["by_domain"]["code"]["speedup_vs_vanilla"],
    ]
    x3 = np.arange(len(cats))
    w3 = 0.34
    cb1 = ax3.bar(x3 - w3 / 2, h200_sp, w3, label="H200 (CUDA Graph)", color="#0f766e", edgecolor="white")
    cb2 = ax3.bar(x3 + w3 / 2, asc_sp, w3, label="910B2 (NPU Graph)", color="#1d4ed8", edgecolor="white")
    for b, v in zip(cb1, h200_sp):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{v:.2f}×", ha="center", fontsize=6.4, fontweight="bold")
    for b, v in zip(cb2, asc_sp):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{v:.2f}×", ha="center", fontsize=6.4, fontweight="bold")
    ax3.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel("Speedup vs. Vanilla (×)")
    ax3.set_title("(c) Cross-Platform Speedup Parity")
    ax3.set_ylim(0, 2.15)
    ax3.legend(frameon=True, loc="upper right", fontsize=7.2)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig5_eager_vs_cudagraph.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_cross_family_qwen25(q25_greedy: dict, fig_dir: Path) -> None:
    """Fig 6: Cross-family generality on Qwen2.5-7B-Instruct (up to 260.9 tok/s / 1.98x speedup)."""
    domains = ["writing", "code", "summarization"]
    domain_labels = ["Open Writing", "Code Refactoring", "Summarization"]
    variants = [
        ("vanilla", "Vanilla Qwen2.5-7B", "#6c757d"),
        ("prompt_lookup_k5", "Prompt Lookup (0B, K=5)", "#f4a261"),
        ("qwen25_0.5b_k5", "Qwen2.5-0.5B Draft (K=5)", "#2a9d8f"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(len(domains))
    width = 0.25

    for i, (key, label, color) in enumerate(variants):
        tps = [q25_greedy[key]["by_domain"][d]["aggregate_tokens_per_sec"] for d in domains]
        sp = [q25_greedy[key]["by_domain"][d]["speedup_vs_vanilla"] for d in domains]
        offset = (i - 1.0) * width
        b1 = ax1.bar(x + offset, tps, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        b2 = ax2.bar(x + offset, sp, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for bar, val in zip(b1, tps):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"{val:.0f}", ha="center", fontsize=7.5)
        for bar, val in zip(b2, sp):
            if key != "vanilla":
                ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04, f"{val:.2f}×", ha="center", fontsize=7.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(domain_labels)
    ax1.set_ylabel("Throughput (tokens/s)")
    ax1.set_title("(a) Qwen2.5-7B Throughput by Domain")
    ax1.set_ylim(0, 315)
    ax1.legend(frameon=True, loc="upper left")

    ax2.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(domain_labels)
    ax2.set_ylabel("Speedup vs. Vanilla (×)")
    ax2.set_title("(b) Qwen2.5-7B Wall-Clock Speedup")
    ax2.set_ylim(0, 2.45)
    ax2.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig6_cross_family_qwen25.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_compact_report_panels(comp: dict, fig_dir: Path) -> None:
    """Render compact 3-panel paper figures combining multi-domain/cross-family and K/T ablations."""
    q3 = comp["qwen3_8b_compiled_greedy"]
    q25 = comp["qwen25_7b_compiled_greedy"]
    domains = ["writing", "code", "summarization"]
    d_labels = ["Writing", "Code", "Summ."]
    x = np.arange(len(domains))

    # 3-panel Domain & Cross-Family figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.2))
    q3_vars = [
        ("vanilla", "Vanilla", "#6c757d"),
        ("prompt_lookup_k5", "Lookup (0B)", "#f4a261"),
        ("qwen3_0.6b_k5", "Qwen3-0.6B", "#2a9d8f"),
        ("qwen3_1.7b_k5", "Qwen3-1.7B", "#264653"),
    ]
    w1 = 0.205
    for i, (k_v, lbl, col) in enumerate(q3_vars):
        sp = [q3[k_v]["by_domain"][d]["speedup_vs_vanilla"] for d in domains]
        bars = ax1.bar(x + (i - 1.5) * w1, sp, w1, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        if k_v != "vanilla":
            y_pad = 0.09 if k_v == "qwen3_0.6b_k5" else 0.025
            for b, v in zip(bars, sp):
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + y_pad, f"{v:.2f}×", ha="center", fontsize=6.3, fontweight="bold")
    ax1.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(d_labels)
    ax1.set_ylabel("Speedup vs. Vanilla (×)")
    ax1.set_title("(a) Qwen3-8B Speedup")
    ax1.set_ylim(0, 2.28)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6)

    w2 = 0.24
    for i, (k_v, lbl, col) in enumerate(q3_vars[1:]):
        tpp = [q3[k_v]["by_domain"][d]["tokens_per_target_pass"] for d in domains]
        bars = ax2.bar(x + (i - 1.0) * w2, tpp, w2, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, tpp):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.07, f"{v:.2f}", ha="center", fontsize=6.8)
    ax2.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(d_labels)
    ax2.set_ylabel("Committed Tok / Pass")
    ax2.set_title("(b) Qwen3-8B Step Efficiency")
    ax2.set_ylim(0, 5.65)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    q25_vars = [
        ("vanilla", "Vanilla 7B", "#6c757d"),
        ("prompt_lookup_k5", "Lookup (0B)", "#f4a261"),
        ("qwen25_0.5b_k5", "Qwen2.5-0.5B", "#2a9d8f"),
    ]
    w3 = 0.24
    for i, (k_v, lbl, col) in enumerate(q25_vars):
        sp = [q25[k_v]["by_domain"][d]["speedup_vs_vanilla"] for d in domains]
        bars = ax3.bar(x + (i - 1.0) * w3, sp, w3, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        if k_v != "vanilla":
            for b, v in zip(bars, sp):
                ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{v:.2f}×", ha="center", fontsize=6.8, fontweight="bold")
    ax3.axhline(1.0, color="#495057", linestyle=":", linewidth=1.0)
    ax3.set_xticks(x)
    ax3.set_xticklabels(d_labels)
    ax3.set_ylabel("Speedup vs. Vanilla (×)")
    ax3.set_title("(c) Qwen2.5-7B Generality")
    ax3.set_ylim(0, 2.38)
    ax3.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_exp_domains_3panel.{ext}", bbox_inches="tight")
    plt.close(fig)

    # 3-panel Hyperparameter Ablations (K speedup, K tok/pass, Temperature T speedup)
    sweeps_k = comp["qwen3_8b_compiled_ablation_k"]["sweeps"]
    sweeps_t = comp["qwen3_8b_compiled_ablation_temp"]
    fig, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(12.4, 3.10))
    k_series = [
        ("qwen3_0.6b", "Qwen3-0.6B", "#2a9d8f", "o"),
        ("qwen3_1.7b", "Qwen3-1.7B", "#264653", "s"),
        ("prompt_lookup", "Lookup (0B)", "#e76f51", "^"),
    ]
    for key, lbl, col, mk in k_series:
        pts = sweeps_k[key]
        ks = [p["k"] for p in pts]
        bx1.plot(ks, [p["speedup_vs_vanilla"] for p in pts], marker=mk, linewidth=1.9, markersize=5.2, color=col, label=lbl)
        bx2.plot(ks, [p["tokens_per_target_pass"] for p in pts], marker=mk, linewidth=1.9, markersize=5.2, color=col, label=lbl)
    bx1.axhline(1.0, color="#6c757d", linestyle=":", linewidth=1.0)
    bx1.set_xlabel("Draft Horizon K")
    bx1.set_ylabel("Speedup (×)")
    bx1.set_title("(a) Speedup vs. Horizon K")
    bx1.set_xticks([1, 2, 3, 4, 5, 6, 8])
    bx1.legend(frameon=True, fontsize=7.6)

    bx2.set_xlabel("Draft Horizon K")
    bx2.set_ylabel("Committed Tok / Pass")
    bx2.set_title("(b) Step Efficiency vs. K")
    bx2.set_xticks([1, 2, 3, 4, 5, 6, 8])
    bx2.legend(frameon=True, fontsize=7.6)

    t_series = [
        ("qwen3_0.6b_k5", "Qwen3-0.6B (K=5)", "#2a9d8f", "o"),
        ("qwen3_1.7b_k5", "Qwen3-1.7B (K=5)", "#264653", "s"),
    ]
    for key, lbl, col, mk in t_series:
        pts = sweeps_t[key]
        bx3.plot([p["temperature"] for p in pts], [p["speedup_vs_vanilla"] for p in pts], marker=mk, linewidth=1.9, markersize=5.2, color=col, label=lbl)
    bx3.axhline(1.0, color="#6c757d", linestyle=":", linewidth=1.0)
    bx3.set_xlabel("Sampling Temperature T")
    bx3.set_ylabel("Speedup (×)")
    bx3.set_title("(c) Temperature Sensitivity")
    bx3.legend(frameon=True, fontsize=7.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_exp_ablations_3panel.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot speculative decoding figures.")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    _setup_style()
    fig_dir = args.results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    kl_path = args.results_dir / "ablation_kl_lossless.json"
    if kl_path.exists():
        plot_kl_convergence(json.loads(kl_path.read_text(encoding="utf-8")), fig_dir)

    compiled_path = args.results_dir / "compiled_cuda_graph_benchmark.json"
    eager_path = args.results_dir / "eager_dynamic_cache_main.json"
    fallback_main = args.results_dir / "main_table.json"

    if compiled_path.exists():
        comp = json.loads(compiled_path.read_text(encoding="utf-8"))
        plot_domain_speedup(comp["qwen3_8b_compiled_greedy"], fig_dir)
        plot_ablation_k(comp["qwen3_8b_compiled_ablation_k"], fig_dir)
        plot_ablation_temp(comp["qwen3_8b_compiled_ablation_temp"], fig_dir)
        if "qwen25_7b_compiled_greedy" in comp:
            plot_cross_family_qwen25(comp["qwen25_7b_compiled_greedy"], fig_dir)
            plot_compact_report_panels(comp, fig_dir)
        e_src = eager_path if eager_path.exists() else fallback_main
        if e_src.exists():
            eager_data = json.loads(e_src.read_text(encoding="utf-8"))
            plot_eager_vs_cudagraph(
                eager_data["qwen3_8b_greedy"],
                comp["qwen3_8b_compiled_greedy"],
                fig_dir,
                results_dir=args.results_dir,
            )
    elif fallback_main.exists():
        mt = json.loads(fallback_main.read_text(encoding="utf-8"))
        plot_domain_speedup(mt["qwen3_8b_greedy"], fig_dir)
        if (args.results_dir / "ablation_k.json").exists():
            plot_ablation_k(json.loads((args.results_dir / "ablation_k.json").read_text(encoding="utf-8")), fig_dir)
        if (args.results_dir / "ablation_temp.json").exists():
            plot_ablation_temp(json.loads((args.results_dir / "ablation_temp.json").read_text(encoding="utf-8")), fig_dir)

    print(f"Saved publication figures (PDF + PNG) to {fig_dir}")


if __name__ == "__main__":
    main()
