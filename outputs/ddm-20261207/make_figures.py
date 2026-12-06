"""Figures for the DDM extension. Run: python -B make_figures.py"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def cumulative(ax, values, label, **kw):
    values = np.sort(np.asarray(values)[np.isfinite(values)])
    ax.plot(values, np.arange(1, len(values) + 1) / len(values), label=label, **kw)


def association_figure():
    d = pd.read_csv(HERE / "paired_parameters.csv")
    assoc = pd.read_csv(HERE / "association.csv").set_index(["model", "analysis"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (model, xt, at) in zip(axes, [("v2", "v2_log_pref_time", "v2_alpha"),
                                          ("ddm", "ddm_log_pref_time", "ddm_alpha")]):
        for block, g in d.groupby("source_block"):
            ax.scatter(g[xt], g[at], s=12, alpha=.45, label=f"Source {int(block)}")
        r = assoc.loc[(model, "all")]
        ax.set(title=f"{model.upper()}: rho = {r.rho:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]",
               xlabel="log(k), waiting time in days", ylabel="alpha (risk parameter)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Cross-task association on the single-click sample (n = 870)")
    fig.tight_layout()
    fig.savefig(HERE / "association_v2_vs_ddm.png", dpi=170)
    plt.close(fig)


def loss_figure():
    d = pd.read_csv(HERE / "heldout_participant_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, task in zip(axes, ["time", "risk"]):
        part = d[d.task.eq(task)]
        for col, label in [("ddm_choice", "DDM"), ("v2_choice", "v2 choice-only"),
                           ("v2_baseline", "Fixed-rate baseline")]:
            cumulative(ax, part[col], label)
        ax.set(xscale="symlog", xlim=(0, None), xlabel="Mean held-out choice log loss",
               title=task.capitalize())
    axes[0].set_ylabel("Cumulative fraction of participants")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "heldout_choice_loss.png", dpi=170)
    plt.close(fig)


def rt_figure():
    d = pd.read_csv(HERE / "heldout_participant_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, task in zip(axes, ["time", "risk"]):
        part = d[d.task.eq(task)]
        cumulative(ax, part["ddm_rt"], "DDM")
        cumulative(ax, part["baseline_rt"], "Log-normal baseline")
        ax.set(xlabel="Mean held-out RT log loss (nats)", title=task.capitalize())
    axes[0].set_ylabel("Cumulative fraction of participants")
    axes[0].legend(fontsize=8)
    fig.suptitle("Reaction-time prediction: DDM vs per-choice log-normal baseline")
    fig.tight_layout()
    fig.savefig(HERE / "heldout_rt_loss.png", dpi=170)
    plt.close(fig)


def recovery_figure():
    d = pd.read_csv(HERE / "recovery_fits.csv")
    d = d[d.success.fillna(False)]
    summary = pd.read_csv(HERE / "recovery_summary.csv").set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, task in zip(axes, ["time", "risk"]):
        g = d[d.task.eq(task)]
        ax.scatter(g.truth_log_pref, g.log_preference, s=12, alpha=.4)
        lo = min(g.truth_log_pref.min(), g.log_preference.min())
        hi = max(g.truth_log_pref.max(), g.log_preference.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(title=f"{task.capitalize()}: rank r = {summary.loc[task, 'rank_logpref']:.3f}",
               xlabel="True log preference", ylabel="Recovered log preference")
    fig.tight_layout()
    fig.savefig(HERE / "recovery.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    association_figure()
    loss_figure()
    rt_figure()
    recovery_figure()
    print("Figures written to", HERE)
