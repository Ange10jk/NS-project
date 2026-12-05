"""Choice-only time/risk course project. Run --help for reproducible entry points."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "guo_2025_time_and_risk"
RAW_HASH = "66cfe601bc66b8c6c47e18bdfbead2f807f39f409af2f9e59b59d6e893b16f90"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC12627198/"
DELAY_STATUS = "user_accepted_inference_wait_200_minus_raw_delay"
# Both value functions use EUR 5 as a fixed scale; beta is specific to this scale.
AMOUNT_SCALE = 5.0
BOUNDS = {"time": [(-11.5, 2.3), (-4.6, 4.6)],
          "risk": [(np.log(.05), np.log(5.0)), (-4.6, 4.6)]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_data(data_dir=DATA, rt_filter=True):
    """Recompute screening from raw data, audit the existing filtered copy read-only."""
    raw_path = data_dir / "raw_combined_choices.csv"
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    require(digest == RAW_HASH, "Raw file changed: review its identity and screening before use.")
    d = pd.read_csv(raw_path)
    original_index = d.iloc[:, 0]
    d["source_block"] = original_index.diff().lt(0).cumsum() + 1
    d["source_row"] = np.arange(2, len(d) + 2)
    d["participant_id"] = ("block" + d.source_block.astype(str)
                            + "_sub" + d.sub_num.astype(str))
    require(d.itc_risk.isin([0, 1]).all(), "Unknown task code")
    d["task"] = d.itc_risk.map({1: "time", 0: "risk"})
    require(d.choice.isin([1, 2]).all(), "Unknown choice code")
    require(np.isfinite(d[["reward", "delay", "prob", "rt"]]).all().all(),
            "Missing or nonfinite trial attributes")
    require(d.groupby("participant_id").size().eq(196).all(), "Unexpected trial count")
    require(not d.duplicated(["participant_id", "pic"]).any(), "Duplicate participant/trial")
    # A source block is NOT automatically a task-version assignment.
    guides = [pd.read_csv(data_dir / f"trial_guide_v{i}.csv").set_index("Name_Qualtrics_trial")
              for i in (1, 2)]
    columns = ["Block_type", "Trial_type", "Probability", "Ambiguity", "Amount", "maxD"]
    require(guides[0][columns].sort_index().equals(guides[1][columns].sort_index()),
            "Guide attributes differ: explicit participant-version mapping is required")
    guide = guides[0].loc[d.pic]
    require(np.array_equal(guide.Block_type.to_numpy(), d.task.map({"time": "D", "risk": "P"})),
            "Guide/task mismatch")
    for raw, col in [("reward", "Amount"), ("prob", "Probability"), ("amb", "Ambiguity")]:
        values = guide[col]
        if col == "Ambiguity":
            # Guide distinguishes exact zero (0.ex) from zero-width ambiguity (0amb).
            # Trial_type remains independently checked; only the numerical width is normalized.
            values = values.replace({"0.ex": "0", "0amb": "0"})
        require(np.allclose(d[raw], pd.to_numeric(values)), f"Guide mismatch: {raw}")
    require(np.allclose(d.delay, d.prob.to_numpy() * pd.to_numeric(guide.maxD).to_numpy()),
            "Unexpected delay conversion")
    require(np.array_equal(d.amb_ex.eq(1), guide.Trial_type.eq("ex").to_numpy()),
            "Exact-condition code mismatch")
    require(np.array_equal(d.catch_pro.eq(1), d.reward.eq(5)), "Catch code mismatch")
    catches = d[d.catch_pro.eq(1)].copy()
    require(catches.groupby("participant_id").size().eq(14).all(), "Expected 14 catch trials")
    errors = catches.assign(error=catches.choice.eq(2)).groupby("participant_id").error.sum()
    passing = errors[errors.lt(2)].index
    passed = d[d.participant_id.isin(passing)]
    exact = passed[passed.amb_ex.eq(1) & passed.catch_pro.eq(2)].copy()
    require(exact.amb.eq(0).all(), "Ambiguous trials entered primary analysis")
    require(exact.groupby(["participant_id", "task"]).size().eq(63).all(),
            "Expected 63 exact ordinary trials per task")
    screened = exact[exact.rt.between(.3, 10)].copy()
    cached = pd.read_csv(data_dir / "filtered_exact_choices.csv")
    require(len(cached) == len(screened), "Cached screen has a different row count")
    fields = ["participant_id", "source_block", "source_row", "task", "choice", "reward",
              "prob", "delay", "rt", "pic"]
    pd.testing.assert_frame_equal(cached[fields].reset_index(drop=True),
                                  screened[fields].reset_index(drop=True), check_dtype=False)
    selected = screened if rt_filter else exact
    selected = selected.copy()
    selected["y"] = selected.choice.eq(2).astype(int)
    selected["amount_a"] = 5.0
    selected["amount_b"] = selected.reward
    selected["delay_a"] = 0.0
    selected["delay_b"] = np.where(selected.task.eq("time"), 200.0 - selected.delay, 0.0)
    selected["prob_a"] = 1.0
    selected["prob_b"] = np.where(selected.task.eq("risk"), selected.prob, 1.0)
    selected["loss_b"] = 0.0
    flow = pd.DataFrame([
        {"stage": name, "participants": frame.participant_id.nunique(), "trials": len(frame)}
        for name, frame in [("raw", d), ("catch_pass", passed), ("exact_noncatch", exact),
                            ("rt_0.3_to_10", screened), ("selected_policy", selected)]])
    audit = {"raw_sha256": digest, "cached_screen_matches": True,
             "rt_filter": rt_filter, "task_trials": selected.task.value_counts().to_dict(),
             "source_blocks": d.groupby("source_block").participant_id.nunique().to_dict(),
             "excluded_catch_participants": len(errors) - len(passing),
             "guide_attributes_equivalent": True,
             "delay_unit": "day", "amount_unit": "EUR", "rt_unit": "second",
             "delay_semantics_status": DELAY_STATUS,
             "delay_mapping": "time only: waiting days = 200 - raw CSV delay; risk delay = 0",
             "mapping_evidence": "User supplied cross-check of public data, guides and paper Figure 2, accepted 2026-12-04; inferred, not recovered preprocessing code",
             "choice_mapping": "1 = fixed EUR 5; 2 = variable option; y = (choice == 2)",
             "risk_loss_amount": "0 EUR, task-model assumption; no separate loss field in CSV",
             "source_caveats": ["1129 public records versus 1128 recruited in paper",
                "80 recomputed catch exclusions versus 36 in paper",
                "196 public rows per person versus 210 designed trials",
                "Source block identifies concatenated data; task version is not inferred",
                "Complement mapping is a user-accepted evidence-based inference; original CSV-to-Stan preprocessing is unavailable",
                "RT is first click; choice/RT alignment must be checked before a DDM"]}
    return selected.reset_index(drop=True), flow, audit


def value_difference(frame, task, log_preference, discount="hyperbolic"):
    """Return VB-VA and derivative with respect to log(k) or log(alpha)."""
    preference = np.exp(log_preference)
    amount = frame.amount_b.to_numpy() / AMOUNT_SCALE
    if task == "time":
        kd = preference * frame.delay_b.to_numpy()
        if discount == "hyperbolic":
            variable = amount / (1 + kd)
            derivative = -amount * kd / (1 + kd) ** 2
        else:
            variable = amount * np.exp(-kd)
            derivative = -variable * kd
    else:
        variable = frame.prob_b.to_numpy() * amount ** preference
        derivative = variable * preference * np.log(amount)
    # Fixed EUR 5 has normalized value 1 in either task, for all parameters.
    return variable - 1.0, derivative


def objective(theta, frame, task, discount="hyperbolic"):
    delta, derivative = value_difference(frame, task, theta[0], discount)
    beta = np.exp(theta[1])
    z = beta * delta
    y = frame.y.to_numpy()
    loss = np.sum(np.logaddexp(0, z) - y * z)
    residual = expit(z) - y
    gradient = np.array([np.sum(residual * beta * derivative), np.sum(residual * z)])
    return loss, gradient


def predict(frame, task, fit, discount="hyperbolic"):
    return expit(fit["beta"] * value_difference(frame, task, fit["log_preference"], discount)[0])


def fit_model(frame, task, discount="hyperbolic"):
    require(len(frame) > 0, "Cannot fit empty trials")
    starts = [-6.0, -3.0, 0.0] if task == "time" else np.log([.25, .75, 1.5])
    results = [minimize(objective, [a, b], args=(frame, task, discount), jac=True,
                        method="L-BFGS-B", bounds=BOUNDS[task])
               for a in starts for b in [-1.0, 1.5]]
    finite = [r for r in results if np.isfinite(r.fun) and np.isfinite(r.x).all()]
    require(bool(finite), "All optimizer starts returned nonfinite values")
    converged = [r for r in finite if r.success]
    best = min(converged or finite, key=lambda r: r.fun)
    limits = np.asarray(BOUNDS[task])
    relative = (best.x - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    boundary = (relative < .01) | (relative > .99)
    near = [r.x[0] for r in finite if r.fun <= best.fun + .01]
    return {"log_preference": float(best.x[0]), "preference": float(np.exp(best.x[0])),
            "beta": float(np.exp(best.x[1])), "nll": float(best.fun),
            "success": bool(best.success), "message": str(best.message),
            "successful_starts": len(converged), "preference_boundary": bool(boundary[0]),
            "beta_boundary": bool(boundary[1]), "constant_choice": bool(frame.y.nunique() < 2),
            "near_optimum_log_preference_span": float(np.ptp(near)),
            "n_trials": len(frame)}


def grouped_split(frame, seed):
    """Whole repeated conditions stay together; alternate shuffled levels within amount."""
    rng = np.random.default_rng(seed)
    keys = ["amount_b", "delay_b", "prob_b", "loss_b"]
    conditions = frame[keys].drop_duplicates()
    chosen = []
    for _, group in conditions.groupby("amount_b", sort=True):
        indices = rng.permutation(group.index.to_numpy())
        chosen.extend(indices[int(rng.integers(0, 2))::2])
    test_keys = set(map(tuple, conditions.loc[chosen, keys].to_numpy()))
    test_mask = np.array([tuple(row) in test_keys for row in frame[keys].to_numpy()])
    require(test_mask.any() and (~test_mask).any(), "Insufficient distinct conditions to split")
    return frame.loc[~test_mask], frame.loc[test_mask]


def rho(x, y):
    x, y = np.asarray(x), np.asarray(y)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.unique(x[good]).size < 2 or np.unique(y[good]).size < 2:
        return float("nan")
    return float(spearmanr(x[good], y[good]).statistic)


def association(fits, seed, bootstrap):
    paired = fits.pivot(index="participant_id", columns="task", values="log_preference")
    quality = fits.assign(flag=(~fits.success | fits.preference_boundary |
                               fits.beta_boundary | fits.constant_choice))
    usable = fits.groupby("participant_id").success.all()
    flags = quality.groupby("participant_id").flag.any()
    sources = fits.groupby("participant_id").source_block.first()
    paired = paired.join(sources).join(usable.rename("converged")).join(flags.rename("flagged"))
    paired["alpha"] = np.exp(paired["risk"])
    rng = np.random.default_rng(seed)
    rows = []
    groups = {"all_converged_exploratory": paired[paired.converged],
              "unflagged_sensitivity": paired[paired.converged & ~paired.flagged]}
    groups.update({f"source_block_{s}": paired[paired.converged & paired.source_block.eq(s)]
                   for s in sorted(sources.unique())})
    for name, group in groups.items():
        values = group[["time", "alpha"]].dropna().to_numpy()
        boot = [rho(*values[rng.integers(0, len(values), len(values))].T)
                for _ in range(bootstrap)] if len(values) >= 3 else []
        valid = np.asarray([v for v in boot if np.isfinite(v)])
        low, high = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
        rows.append({"analysis": name, "n": len(values),
                     "rho": rho(*values.T) if len(values) else np.nan,
                     "ci_low": low, "ci_high": high, "valid_bootstrap": len(valid),
                     "requested_bootstrap": bootstrap})
    return paired.reset_index(), pd.DataFrame(rows)


def fit_pipeline(data, output, args):
    fits, predictions, splits = [], [], []
    groups = list(data.groupby(["participant_id", "task"], sort=True))
    for number, ((participant, task), frame) in enumerate(groups):
        seed = args.seed + number
        full = fit_model(frame, task, args.discount)
        fits.append({"participant_id": participant, "task": task,
                     "source_block": int(frame.source_block.iloc[0]), **full})
        train, test = grouped_split(frame, seed)
        trained = fit_model(train, task, args.discount)
        p = predict(test, task, trained, args.discount)
        base = (train.y.sum() + .5) / (len(train) + 1)  # training-only Jeffreys smoothing
        pred = test[["participant_id", "source_block", "task", "source_row", "y",
                     "amount_b", "delay_b", "prob_b"]].copy()
        pred["predicted"] = p
        pred["baseline"] = base
        pred["train_success"] = trained["success"]
        z = trained["beta"] * value_difference(test, task, trained["log_preference"], args.discount)[0]
        pred["model_log_loss"] = np.logaddexp(0, z) - test.y.to_numpy() * z
        pred["baseline_log_loss"] = -(test.y * np.log(base) + (1 - test.y) * np.log1p(-base))
        predictions.append(pred)
        for repeat in range(args.split_repeats):
            half_a, half_b = grouped_split(frame, seed + 10000 + repeat * 100000)
            a, b = (fit_model(half, task, args.discount) for half in (half_a, half_b))
            splits.append({"participant_id": participant, "task": task, "repeat": repeat,
                           "log_preference_a": a["log_preference"],
                           "log_preference_b": b["log_preference"],
                           "success_a": a["success"], "success_b": b["success"],
                           "boundary_a": a["preference_boundary"],
                           "boundary_b": b["preference_boundary"]})
        if (number + 1) % 20 == 0 or number + 1 == len(groups):
            print(f"Fitted {number + 1}/{len(groups)} participant/task pairs", flush=True)
    fits = pd.DataFrame(fits)
    predictions = pd.concat(predictions, ignore_index=True)
    csv(fits, output / "parameters.csv")
    csv(predictions, output / "heldout_predictions.csv")
    scores = predictions.groupby(["participant_id", "task", "train_success"], as_index=False)[
        ["model_log_loss", "baseline_log_loss"]].mean()
    scores["improvement"] = scores.baseline_log_loss - scores.model_log_loss
    csv(scores, output / "heldout_scores.csv")
    paired, associations = association(fits, args.seed, args.bootstrap)
    csv(paired, output / "paired_parameters.csv")
    csv(associations, output / "associations_exploratory.csv")
    if splits:
        splits = pd.DataFrame(splits)
        csv(splits, output / "split_half_parameters.csv")
        reliability = []
        for (task, repeat), group in splits.groupby(["task", "repeat"]):
            good = group[group.success_a & group.success_b]
            reliability.append({"task": task, "repeat": repeat, "n_total": len(group),
                                "n_converged": len(good),
                                "rank_reliability": rho(good.log_preference_a, good.log_preference_b)})
        csv(pd.DataFrame(reliability), output / "split_half_reliability.csv")
    make_plots(data, predictions, paired, output)
    quality = {"participant_task_fits": len(fits), "optimizer_failures": int((~fits.success).sum()),
               "preference_boundaries": int(fits.preference_boundary.sum()),
               "beta_boundaries": int(fits.beta_boundary.sum()),
               "constant_choice_fits": int(fits.constant_choice.sum()),
               "heldout_fit_failures": int((~scores.train_success).sum()),
               "heldout_mean_by_participant": scores.groupby("task")[[
                   "model_log_loss", "baseline_log_loss", "improvement"]].mean().to_dict(),
               "inference_status": "exploratory_pending_recovery_reliability_and_predictive_review",
               "parameter_uncertainty": "Not estimated: bootstrap covers participant sampling only"}
    write_json(output / "fit_summary.json", quality)
    return quality


def make_plots(data, predictions, paired, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, task in zip(axes, ["time", "risk"]):
        x = "delay_b" if task == "time" else "prob_b"
        behavior = data[data.task.eq(task)].groupby(["amount_b", x]).y.mean().reset_index()
        for amount, group in behavior.groupby("amount_b"):
            ax.plot(group[x], group.y, marker=".", label=f"EUR {amount:g}")
        ax.set(xlabel="Waiting time (days)" if task == "time" else "Win probability",
               ylabel="Variable option choice rate", title=task, ylim=(-.03, 1.03))
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(output / "behavior.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, task in zip(axes, ["time", "risk"]):
        part = predictions[predictions.task.eq(task) & predictions.train_success].copy()
        part["bin"] = pd.cut(part.predicted, np.linspace(0, 1, 11), include_lowest=True)
        cal = part.groupby("bin", observed=True)[["predicted", "y"]].mean()
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.plot(cal.predicted, cal.y, "o-")
        ax.set(xlabel="Held-out prediction", ylabel="Observed choice rate", title=task)
    fig.tight_layout(); fig.savefig(output / "calibration.png", dpi=150); plt.close(fig)
    fig = plt.figure(figsize=(7, 6))
    grid = fig.add_gridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], hspace=.05, wspace=.05)
    ax = fig.add_subplot(grid[1, 0]); top = fig.add_subplot(grid[0, 0], sharex=ax)
    right = fig.add_subplot(grid[1, 1], sharey=ax)
    for block, group in paired[paired.converged].groupby("source_block"):
        ax.scatter(group.time, group.alpha, s=18, alpha=.5, label=f"Source {block}")
    flag = paired[paired.flagged & paired.converged]
    ax.scatter(flag.time, flag.alpha, marker="x", color="black", s=18, label="Diagnostic flag")
    top.hist(paired.loc[paired.converged, "time"], bins=20)
    right.hist(paired.loc[paired.converged, "alpha"], bins=20, orientation="horizontal")
    top.tick_params(labelbottom=False); right.tick_params(labelleft=False)
    ax.set(xlabel="log(k), waiting time in days", ylabel="alpha")
    fig.suptitle("Exploratory association", y=.98, fontsize=11)
    ax.legend(fontsize=7)
    fig.savefig(output / "association_exploratory.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def recovery_pipeline(data, output, args):
    """Simulate on real per-person condition sets, including cross-task correlations."""
    rng = np.random.default_rng(args.seed)
    people = sorted(data.participant_id.unique())
    records, correlations = [], []
    for target in [0.0, -.5, .5]:
        # Gaussian-copula latent correlation corresponding to desired population Spearman rho.
        latent = 2 * np.sin(np.pi * target / 6)
        for repeat in range(args.recovery_repeats):
            z = rng.multivariate_normal([0, 0], [[1, latent], [latent, 1]], args.recovery_n)
            log_k = -3 + z[:, 0]
            log_alpha = np.log(.65) + .35 * z[:, 1]
            estimates = {"time": [], "risk": []}
            truths = {"time": log_k, "risk": log_alpha}
            successful = []
            for i in range(args.recovery_n):
                participant = people[int(rng.integers(len(people)))]
                pair_ok = True
                for task in ["time", "risk"]:
                    frame = data[data.participant_id.eq(participant) & data.task.eq(task)].copy()
                    beta = [.5, 2., 8.][i % 3]
                    truth = {"log_preference": truths[task][i], "beta": beta}
                    frame["y"] = rng.binomial(1, predict(frame, task, truth, args.discount))
                    fitted = fit_model(frame, task, args.discount)
                    estimates[task].append(fitted["log_preference"])
                    pair_ok &= fitted["success"]
                    records.append({"target_rho": target, "repeat": repeat, "simulated_id": i,
                                    "template_id": participant, "task": task,
                                    "true_log_preference": truths[task][i], "true_beta": beta, **fitted})
                successful.append(pair_ok)
            mask = np.asarray(successful)
            correlations.append({"target_population_rho": target, "repeat": repeat,
                                 "simulated_n": args.recovery_n, "converged_pairs": int(mask.sum()),
                                 "realized_true_rho": rho(log_k[mask], log_alpha[mask]),
                                 "recovered_rho": rho(np.array(estimates["time"])[mask],
                                                      np.array(estimates["risk"])[mask])})
            print(f"Recovery: target rho={target:+.1f}, repetition {repeat + 1}", flush=True)
    recovery = pd.DataFrame(records)
    csv(recovery, output / "recovery_parameters.csv")
    csv(pd.DataFrame(correlations), output / "recovery_correlations.csv")
    summary = []
    for (task, beta), group in recovery.groupby(["task", "true_beta"]):
        good = group[group.success]
        summary.append({"task": task, "true_beta": beta, "n": len(group),
                        "n_converged": len(good), "boundaries": int(group.preference_boundary.sum()),
                        "rank_recovery": rho(good.true_log_preference, good.log_preference),
                        "log_parameter_rmse": float(np.sqrt(np.mean(
                            (good.true_log_preference - good.log_preference) ** 2)))})
    csv(pd.DataFrame(summary), output / "recovery_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task in zip(axes, ["time", "risk"]):
        for beta, group in recovery[recovery.task.eq(task)].groupby("true_beta"):
            ax.scatter(group.true_log_preference, group.log_preference, s=15, alpha=.5,
                       label=f"beta={beta:g}")
        ax.set(xlabel="True log parameter", ylabel="Recovered log parameter", title=task)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "recovery.png", dpi=150); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "fit", "recovery", "all"])
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--limit", type=int, help="Random participant subset for smoke runs only")
    parser.add_argument("--discount", choices=["hyperbolic", "exponential"], default="hyperbolic")
    parser.add_argument("--no-rt-filter", action="store_true", help="Keep exact trials before RT exclusion")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="Label this run as a software diagnostic; no substantive inference")
    parser.add_argument("--split-repeats", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--recovery-n", type=int, default=60)
    parser.add_argument("--recovery-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    require(args.bootstrap > 0 and args.recovery_n >= 3 and args.recovery_repeats > 0
            and args.split_repeats >= 0, "Invalid replication count")
    require(args.limit is None or args.limit >= 3, "--limit must be at least 3")
    output = args.output or ROOT / "outputs" / (args.stage + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    require(not output.exists() or not any(output.iterdir()), "Output directory must be empty; choose a new run name")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "python": sys.version, "platform": platform.platform(),
                "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                             "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "bounds_in_log_space": BOUNDS, "amount_scale_eur": AMOUNT_SCALE,
                "model_provenance": {"value_functions": PAPER,
                                     "choice_rule": "Project's choice-only logistic simplification; not paper DDM"},
                "delay_semantics_status": DELAY_STATUS,
                "inference_valid": False,
                "inference_note": "Mapping adopted; scientific validity still requires model validation",
                "scope": "participant_subset_smoke" if args.limit else "all_eligible_participants"}
    write_json(output / "manifest.json", manifest)
    try:
        data, flow, audit = load_data(args.data_dir, not args.no_rt_filter)
        csv(flow, output / "sample_flow.csv")
        write_json(output / "data_audit.json", audit)
        condition_rates = data.groupby(["source_block", "task", "amount_b", "delay_b", "prob_b"],
                                       as_index=False).agg(choice_rate=("y", "mean"), trials=("y", "size"))
        csv(condition_rates, output / "condition_choice_rates.csv")
        if args.limit:
            people = np.random.default_rng(args.seed).choice(sorted(data.participant_id.unique()),
                         min(args.limit, data.participant_id.nunique()), replace=False)
            data = data[data.participant_id.isin(people)].copy()
        manifest["analyzed_participants"] = data.participant_id.nunique()
        manifest["analyzed_trials"] = len(data)
        csv(data.groupby(["participant_id", "source_block", "task"]).size().rename("trials").reset_index(),
            output / "participant_counts.csv")
        # Raw fields kept intact; normalized fields make ignored task attributes explicit.
        csv(data, output / "analysis_trials.csv")
        if args.stage in ["recovery", "all"]:
            recovery_pipeline(data, output, args)
        if args.stage in ["fit", "all"]:
            fit_pipeline(data, output, args)
        manifest["status"] = "completed"
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
    print(f"Outputs: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
