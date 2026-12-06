"""Value-based drift-diffusion extension: joint (choice, RT) modeling of time and risk preferences.

Single-click trials only (dum_change_mind == 1). Value functions and the v2 split are reused
from the archived choice-only analysis, so DDM is compared to v2 on identical participants,
trials and held-out conditions. Run `python -B ddm.py all` inside this directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
OUT = HERE
ROOT = HERE.parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import analysis as a

V2 = HERE.parent / "regularization-20261205"
OLD = HERE.parent / "full-sample-20261204"
SEED = 20261207
GRID = [0.5, 2.0, 8.0]
K_TERMS = 150
NS = np.arange(1, K_TERMS + 1)
SIN_HALF = np.sin(NS * np.pi / 2)[None, :]
A_CENTER, A_SCALE = 0.0, 0.7          # log boundary, weak shrinkage at a = 1
T_CENTER, T_SCALE = 0.0, 1.0          # logit(t0 fraction), weak shrinkage at midpoint
T0_LO = 0.05
ACC = 0.15                            # decision time floor; keeps first-passage series stable


def save(frame, name):
    a.csv(frame, OUT / f"{name}.csv")


def robust_prior(values, floors):
    values = np.asarray([v for v in values if np.all(np.isfinite(v))])
    center = np.median(values, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(values - center), axis=0), floors)
    return center, scale


# --------------------------------------------------------------------------------------
# First-passage density and simulation
# --------------------------------------------------------------------------------------
def s_half(t, boundary):
    """Sum-of-exponentials term for a symmetric start (x = a/2). t: (n,), boundary: scalar."""
    return (NS[None, :] * np.exp(-NS[None, :] ** 2 * np.pi ** 2 * t[:, None] / (2 * boundary ** 2))
            * SIN_HALF).sum(axis=1)


def log_joint_density(rt, y, a_bound, log_pref, beta, t0, task, frame):
    """Log joint density f(choice, RT) evaluated at the chosen boundary."""
    delta, _ = a.value_difference(frame, task, log_pref)
    z = beta * delta
    drift = z / a_bound
    t = rt - t0
    if np.any(t <= 0.05):
        return None
    sign = np.where(y == 1, 1.0, -1.0)
    log_s = np.log(np.maximum(s_half(t, a_bound), 1e-300))
    logf = np.log(np.pi) - 2 * np.log(a_bound) + sign * z / 2 - 0.5 * drift ** 2 * t + log_s
    return logf if np.all(np.isfinite(logf)) else None


def fit_ddm(frame, task, strength, priors, t0_hi, start_pref, start_beta, starts_extra=None):
    """Penalized MAP fit of (log k / log alpha, beta, a, t0) for one participant-task."""
    if len(frame) < 3 or not (t0_hi > T0_LO + 0.01):
        return dict(success=False, n=len(frame), reason="insufficient trials or RT range")
    y = frame.y.to_numpy()
    rt = frame.rt.to_numpy()
    pc = {k: float(v[0]) for k, v in priors.items()}
    ps = {k: float(v[1]) for k, v in priors.items()}
    w = {k: strength / ps[k] ** 2 for k in priors}

    def t0_of(u):
        return T0_LO + (t0_hi - T0_LO) * expit(u)

    def objective(theta):
        lp, lb, la, ut = theta
        a_bound, beta = np.exp(la), np.exp(lb)
        logf = log_joint_density(rt, y, a_bound, lp, beta, t0_of(ut), task, frame)
        if logf is None:
            return 1e9
        pen = 0.5 * (w["pref"] * (lp - pc["pref"]) ** 2 + w["beta"] * (lb - pc["beta"]) ** 2
                     + w["a"] * (la - pc["a"]) ** 2 + w["t0"] * (ut - pc["t0"]) ** 2)
        return float(-logf.sum() + pen)

    starts = [[start_pref, start_beta, np.log(0.8), logit(0.35)],
              [start_pref, start_beta, np.log(1.5), logit(0.65)],
              [pc["pref"], pc["beta"], A_CENTER, T_CENTER]]
    if starts_extra:
        starts = starts_extra + starts
    bounds = [a.BOUNDS[task][0], a.BOUNDS[task][1], (np.log(0.2), np.log(5.0)), (-4.0, 4.0)]
    results = [minimize(objective, s, method="L-BFGS-B", bounds=bounds) for s in starts]
    finite = [r for r in results if np.isfinite(r.fun) and np.all(np.isfinite(r.x))]
    if not finite:
        return dict(success=False, n=len(frame), reason="no finite optimum")
    best = min([r for r in finite if r.success] or finite, key=lambda r: r.fun)
    lp, lb, la, ut = best.x
    rel = [(best.x[0] - bounds[0][0]) / (bounds[0][1] - bounds[0][0]),
           (best.x[1] - bounds[1][0]) / (bounds[1][1] - bounds[1][0]),
           (best.x[2] - bounds[2][0]) / (bounds[2][1] - bounds[2][0]),
           (best.x[3] - bounds[3][0]) / (bounds[3][1] - bounds[3][0])]
    return dict(log_preference=float(lp), preference=float(np.exp(lp)), beta=float(np.exp(lb)),
                boundary=float(np.exp(la)), t0=float(t0_of(ut)), t0_fraction=float(expit(ut)),
                nll=float(best.fun), success=bool(best.success), n=int(len(frame)),
                bounds_hit=int(sum((r < .01) or (r > .99) for r in rel)),
                constant_choice=bool(np.unique(y).size == 1))


def simulate(frame, task, params, t0_hi, rng):
    """Draw (choice, RT) from the fitted DDM, conditional on the 0.3-10 s window."""
    delta = a.value_difference(frame, task, params["log_preference"])[0]
    a_bound, beta, t0 = params["boundary"], params["beta"], min(params["t0"], t0_hi - 0.05)
    v = beta * delta / a_bound
    y = (rng.random(len(frame)) < expit(a_bound * v)).astype(int)
    grid = np.linspace(0.10, 10.0, 1600)
    log_s = np.log(np.maximum(s_half(grid, a_bound), 1e-300))
    log_pre = np.log(np.pi) - 2 * np.log(a_bound)
    base = log_pre + log_s[:, None] - 0.5 * v[None, :] ** 2 * grid[:, None]
    log_up = base + v[None, :] * a_bound / 2
    log_low = base - v[None, :] * a_bound / 2
    window = (grid + t0 >= 0.3) & (grid + t0 <= 10.0)
    rt = np.empty(len(frame))
    for i in range(len(frame)):
        logdens = np.where(window, log_up[:, i] if y[i] == 1 else log_low[:, i], -np.inf)
        top = logdens.max()
        dens = np.exp(logdens - top) if np.isfinite(top) else np.zeros_like(logdens)
        cdf = np.cumsum(dens)
        idx = min(int(np.searchsorted(cdf, rng.random() * cdf[-1])), len(grid) - 1) if cdf[-1] > 0 else 0
        rt[i] = grid[idx] + t0
    return y, rt


# --------------------------------------------------------------------------------------
# Choice-only v2 refit (for the common-sample reference)
# --------------------------------------------------------------------------------------
def fit_choice(frame, task, strength, center, scale):
    y = frame.y.to_numpy()
    amount = frame.amount_b.to_numpy() / a.AMOUNT_SCALE
    delay, prob, log_amount = frame.delay_b.to_numpy(), frame.prob_b.to_numpy(), np.log(amount)
    precision = strength / np.asarray(scale) ** 2 if strength else np.zeros(2)
    center = np.asarray(center) if strength else np.zeros(2)

    def objective(theta):
        preference, beta = np.exp(theta)
        if task == "time":
            kd = preference * delay
            value = amount / (1 + kd)
            derivative = -value * kd / (1 + kd)
        else:
            value = prob * amount ** preference
            derivative = value * preference * log_amount
        z = beta * (value - 1)
        residual = expit(z) - y
        offset = theta - center
        nll = np.sum(np.logaddexp(0, z) - y * z)
        grad = np.array([np.sum(residual * beta * derivative), np.sum(residual * z)]) + precision * offset
        return nll + .5 * np.dot(precision, offset ** 2), grad

    levels = [-6., -3., 0.] if task == "time" else np.log([.25, .75, 1.5])
    results = [minimize(objective, [x, b], jac=True, method="L-BFGS-B", bounds=a.BOUNDS[task])
               for x in levels for b in [-1., 1.5]]
    finite = [r for r in results if np.isfinite(r.fun) and np.all(np.isfinite(r.x))]
    best = min([r for r in finite if r.success] or finite, key=lambda r: r.fun)
    return dict(log_preference=float(best.x[0]), preference=float(np.exp(best.x[0])),
                beta=float(np.exp(best.x[1])), success=bool(best.success), n=len(y),
                constant_choice=bool(np.unique(y).size == 1))


# --------------------------------------------------------------------------------------
# Prediction helpers
# --------------------------------------------------------------------------------------
def choice_logloss(frame, task, params):
    z = params["beta"] * a.value_difference(frame, task, params["log_preference"])[0]
    return np.logaddexp(0, z) - frame.y.to_numpy() * z


def ddm_rt_logloss(frame, task, params):
    """Negative log conditional density f(RT | choice) for each trial."""
    y, rt = frame.y.to_numpy(), frame.rt.to_numpy()
    logf = log_joint_density(rt, y, params["boundary"], params["log_preference"],
                             params["beta"], params["t0"], task, frame)
    if logf is None:
        return None
    z = params["beta"] * a.value_difference(frame, task, params["log_preference"])[0]
    sign = np.where(y == 1, 1.0, -1.0)
    log_choice = np.log(expit(sign * z) + 1e-300)
    return -(logf - log_choice)


def lognormal_rt_logloss(train, test):
    """Per-choice log-normal RT baseline estimated on training trials only."""
    out = np.full(len(test), np.nan)
    pooled = np.log(train.rt.to_numpy())
    for choice in (0, 1):
        tr = np.log(train.loc[train.y.eq(choice), "rt"].to_numpy())
        if len(tr) < 5:
            tr = pooled
        if len(tr) < 2:
            continue
        mu, sigma = tr.mean(), max(tr.std(ddof=0), 1e-3)
        sel = test.y.eq(choice).to_numpy()
        if sel.any():
            x = np.log(test.loc[sel, "rt"].to_numpy())
            out[sel] = x + np.log(sigma) + .5 * np.log(2 * np.pi) + (x - mu) ** 2 / (2 * sigma ** 2)
    return out


# --------------------------------------------------------------------------------------
# Data assembly
# --------------------------------------------------------------------------------------
def load():
    data, _, audit = a.load_data()
    split = pd.read_csv(V2 / "split.csv")
    data = data.merge(split, on="source_row", how="left", validate="one_to_one")
    raw = pd.read_csv(ROOT / "guo_2025_time_and_risk" / "raw_combined_choices.csv")
    single = data[data.dum_change_mind.eq(1)].copy()
    counts = single.groupby(["participant_id", "task", "split"]).size().unstack(fill_value=0)
    for c in ["inner_train", "inner_test", "test"]:
        if c not in counts:
            counts[c] = 0
    counts["train"] = counts["inner_train"] + counts["inner_test"]
    eligible = counts[(counts["test"] >= 3) & (counts["train"] >= 10)]
    eval_pids = eligible.groupby("participant_id").size()
    eval_pids = sorted(eval_pids[eval_pids == 2].index)
    audit_rows = []
    for task in ["time", "risk"]:
        t = data[data.task.eq(task)]
        s = single[single.task.eq(task)]
        for block in sorted(t.source_block.unique()):
            tb, sb = t[t.source_block.eq(block)], s[s.source_block.eq(block)]
            audit_rows.append(dict(task=task, source_block=int(block),
                                   participants=tb.participant_id.nunique(), trials=len(tb),
                                   single_trials=len(sb), single_fraction=round(len(sb) / len(tb), 4),
                                   participants_single=sb.participant_id.nunique()))
    audit_df = pd.DataFrame(audit_rows)
    return data, single, eval_pids, counts, audit_df, audit


def t0_upper(frame):
    return float(min(frame.rt.min() - ACC, 1.5))


def priors_for(task, which):
    cfg = json.loads((V2 / "config.json").read_text(encoding="utf-8"))
    c, s = cfg[which][task]["center"], cfg[which][task]["scale"]
    return dict(pref=(c[0], s[0]), beta=(c[1], s[1]), a=(A_CENTER, A_SCALE), t0=(T_CENTER, T_SCALE))


# --------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------
def stage_audit(data, single, eval_pids, counts, audit_df, audit):
    save(audit_df, "single_click_audit")
    flow = pd.DataFrame([
        dict(stage="screened_exact", trials=len(data), participants=data.participant_id.nunique()),
        dict(stage="single_click", trials=len(single), participants=single.participant_id.nunique()),
        dict(stage="single_click_both_tasks", trials=len(single[single.participant_id.isin(eval_pids)]),
             participants=len(eval_pids)),
    ])
    save(flow, "participant_flow")
    save(counts.reset_index(), "single_click_counts")
    return dict(raw_sha256=audit["raw_sha256"], evaluated_participants=len(eval_pids),
                single_click_trials=int(len(single)),
                single_click_trials_evaluable=int(len(single[single.participant_id.isin(eval_pids)])))


def stage_tune(single, eval_pids):
    rows = []
    for i, pid in enumerate(eval_pids):
        for task in ["time", "risk"]:
            full = single[(single.participant_id.eq(pid)) & (single.task.eq(task))]
            inner_tr = full[full.split.eq("inner_train")]
            inner_te = full[full.split.eq("inner_test")]
            if len(inner_tr) < 5 or len(inner_te) < 3:
                continue
            priors = priors_for(task, "outer_priors")
            ref = v2_fits[(v2_fits.participant_id.eq(pid)) & (v2_fits.task.eq(task))]
            sp = float(ref.log_preference.iloc[0]) if len(ref) else priors["pref"][0]
            sb = float(np.log(ref.beta.iloc[0])) if len(ref) else priors["beta"][0]
            for strength in GRID:
                fit = fit_ddm(inner_tr, task, strength, priors, t0_upper(full), sp, sb)
                if not fit.get("success"):
                    continue
                rows.append(dict(task=task, participant_id=pid, strength=strength,
                                 choice_loss=float(choice_logloss(inner_te, task, fit).mean()),
                                 n=fit["n"], bounds_hit=fit["bounds_hit"]))
        if (i + 1) % 100 == 0:
            print("Tuning", i + 1, flush=True)
    scores = pd.DataFrame(rows)
    save(scores, "inner_scores")
    summary = scores.groupby(["task", "strength"]).choice_loss.mean()
    selected = {task: float(summary.loc[task].idxmin()) for task in ["time", "risk"]}
    return selected, scores


def stage_compare(single, eval_pids, selected):
    v2 = pd.read_csv(V2 / "outer_training_fits.csv")
    v2 = v2[v2.model.eq("regularized")]
    look = {(r.participant_id, r.task): r for r in v2.itertuples()}
    preds, fits = [], []
    for i, pid in enumerate(eval_pids):
        for task in ["time", "risk"]:
            full = single[(single.participant_id.eq(pid)) & (single.task.eq(task))]
            train = full[full.split.isin(["inner_train", "inner_test"])]
            test = full[full.split.eq("test")]
            if len(train) < 5 or len(test) < 3:
                continue
            ref = look.get((pid, task))
            pr = priors_for(task, "outer_priors")
            sp = float(ref.log_preference) if ref is not None else pr["pref"][0]
            sb = float(np.log(ref.beta)) if ref is not None else pr["beta"][0]
            fit = fit_ddm(train, task, selected[task], pr, t0_upper(full), sp, sb)
            if not fit.get("success"):
                continue
            # choice-only v2 refit on the identical single-click training trials
            v2fit = fit_choice(train, task, 8.0, (pr["pref"][0], pr["beta"][0]),
                               (pr["pref"][1], pr["beta"][1]))
            base_p = (train.y.sum() + .5) / (len(train) + 1)
            fits.append(dict(participant_id=pid, task=task, source_block=int(full.source_block.iloc[0]),
                             **{k: fit[k] for k in ["log_preference", "preference", "beta", "boundary",
                                                     "t0", "success", "bounds_hit", "nll", "n"]}))
            block = test[["participant_id", "task", "source_block", "source_row", "y"]].copy()
            block["ddm_choice"] = choice_logloss(test, task, fit)
            ddm_rt = ddm_rt_logloss(test, task, fit)
            block["ddm_rt"] = ddm_rt if ddm_rt is not None else np.nan
            block["baseline_rt"] = lognormal_rt_logloss(train, test)
            block["v2_choice"] = choice_logloss(test, task, v2fit)
            block["v2_baseline"] = -(test.y * np.log(base_p) + (1 - test.y) * np.log1p(-base_p))
            preds.append(block)
        if (i + 1) % 100 == 0:
            print("Outer DDM", i + 1, flush=True)
    pred = pd.concat(preds, ignore_index=True)
    save(pred, "heldout_trials")
    save(pd.DataFrame(fits), "ddm_train_parameters")
    people = pred.groupby(["participant_id", "task", "source_block"], as_index=False).agg(
        ddm_choice=("ddm_choice", "mean"), v2_choice=("v2_choice", "mean"),
        v2_baseline=("v2_baseline", "mean"), ddm_rt=("ddm_rt", "mean"),
        baseline_rt=("baseline_rt", "mean"), n=("y", "size"))
    save(people, "heldout_participant_scores")
    rng = np.random.default_rng(SEED)
    rows = []
    for task, group in people.groupby("task"):
        for metric, models in [("choice", [("ddm_choice", "v2_choice", "ddm_vs_v2"),
                                            ("ddm_choice", "v2_baseline", "ddm_vs_baseline"),
                                            ("v2_choice", "v2_baseline", "v2_vs_baseline")]),
                               ("rt", [("ddm_rt", "baseline_rt", "ddm_vs_lognormal")])]:
            idx = rng.integers(0, len(group), (2000, len(group)))
            for model, reference, label in models:
                d = (group[model] - group[reference]).to_numpy()
                valid = np.isfinite(d)
                dmean = d[valid].mean() if valid.any() else np.nan
                boot = d[valid][rng.integers(0, valid.sum(), (2000, valid.sum()))].mean(axis=1) if valid.sum() else []
                low, high = (np.quantile(boot, [.025, .975]) if len(boot) else (np.nan, np.nan))
                rows.append(dict(task=task, metric=metric, comparison=label, n=int(valid.sum()),
                                 model_mean=group[model].mean(), reference_mean=group[reference].mean(),
                                 difference=dmean, ci_low=low, ci_high=high,
                                 fraction_better=float((d[valid] < 0).mean()) if valid.any() else np.nan))
    save(pd.DataFrame(rows), "outer_comparison")
    return pred, people, pd.DataFrame(rows)


def stage_association(single, eval_pids, selected):
    fits = []
    for i, pid in enumerate(eval_pids):
        for task in ["time", "risk"]:
            full = single[(single.participant_id.eq(pid)) & (single.task.eq(task))]
            if len(full) < 5:
                continue
            ref = fit_choice(full, task, 8.0, *[priors_for(task, "full_refit_priors")[k]
                                               for k in ("pref", "beta")])
            ddm = fit_ddm(full, task, selected[task], priors_for(task, "full_refit_priors"),
                          t0_upper(full), ref["log_preference"], np.log(ref["beta"]))
            if not ddm.get("success"):
                continue
            fits.append(dict(participant_id=pid, task=task, source_block=int(full.source_block.iloc[0]),
                             v2_log_pref=ref["log_preference"],
                             ddm_log_pref=ddm["log_preference"], ddm_beta=ddm["beta"],
                             ddm_boundary=ddm["boundary"], ddm_t0=ddm["t0"]))
        if (i + 1) % 100 == 0:
            print("Full DDM", i + 1, flush=True)
    fits = pd.DataFrame(fits)
    save(fits, "full_parameters")
    wide = fits.pivot(index="participant_id", columns="task",
                      values=["v2_log_pref", "ddm_log_pref", "ddm_beta", "ddm_boundary", "ddm_t0"]).dropna()
    wide.columns = [f"{m}_{t}" for m, t in wide.columns]
    wide = wide.reset_index()
    wide["source_block"] = fits.groupby("participant_id").source_block.first().reindex(wide.participant_id).to_numpy()
    wide["v2_alpha"] = np.exp(wide["v2_log_pref_risk"])
    wide["ddm_alpha"] = np.exp(wide["ddm_log_pref_risk"])
    save(wide, "paired_parameters")
    rng = np.random.default_rng(SEED)
    rows = []
    for label, tcol, rcol in [("v2", "v2_log_pref_time", "v2_alpha"),
                              ("ddm", "ddm_log_pref_time", "ddm_alpha")]:
        values = wide[[tcol, rcol]].dropna().to_numpy()
        boot = [a.rho(*values[rng.integers(0, len(values), len(values))].T) for _ in range(2000)]
        boot = np.asarray([b for b in boot if np.isfinite(b)])
        rows.append(dict(model=label, analysis="all", n=len(values), rho=a.rho(*values.T),
                         ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975)))
        for block, g in wide.groupby("source_block"):
            v = g[[tcol, rcol]].dropna().to_numpy()
            rows.append(dict(model=label, analysis=f"source_block_{int(block)}", n=len(v),
                             rho=a.rho(*v.T), ci_low=np.nan, ci_high=np.nan))
    # paired delta rho
    sub = wide[["v2_log_pref_time", "v2_alpha", "ddm_log_pref_time", "ddm_alpha"]].dropna()
    delta = []
    for _ in range(2000):
        s = sub.iloc[rng.integers(0, len(sub), len(sub))]
        delta.append(a.rho(s.ddm_log_pref_time, s.ddm_alpha) - a.rho(s.v2_log_pref_time, s.v2_alpha))
    delta = np.asarray([d for d in delta if np.isfinite(d)])
    rows.append(dict(model="ddm_minus_v2", analysis="all", n=len(sub),
                     rho=float(a.rho(sub.ddm_log_pref_time, sub.ddm_alpha)
                               - a.rho(sub.v2_log_pref_time, sub.v2_alpha)),
                     ci_low=np.quantile(delta, .025), ci_high=np.quantile(delta, .975)))
    assoc = pd.DataFrame(rows)
    save(assoc, "association")
    # rank agreement between DDM and v2 preferences
    agree = []
    for task in ["time", "risk"]:
        v = wide[[f"v2_log_pref_{task}", f"ddm_log_pref_{task}"]].dropna()
        agree.append(dict(task=task, spearman=a.rho(v.iloc[:, 0], v.iloc[:, 1]), n=len(v)))
    save(pd.DataFrame(agree), "rank_agreement")
    return assoc, wide


def stage_recovery(single, eval_pids, selected):
    rng = np.random.default_rng(SEED + 1)
    people = list(eval_pids)
    templates = {}
    for pid in people:
        for task in ["time", "risk"]:
            templates[(pid, task)] = single[(single.participant_id.eq(pid)) & (single.task.eq(task))]
    ct = priors_for("time", "full_refit_priors")
    cr = priors_for("risk", "full_refit_priors")
    records, correlations = [], []
    for target in [-0.5, 0.0, 0.5]:
        latent = 2 * np.sin(np.pi * target / 6)
        z = rng.multivariate_normal([0, 0], [[1, latent], [latent, 1]], size=60)
        for i in range(60):
            pid = people[int(rng.integers(len(people)))]
            truth = {}
            for col, task, pr in [(0, "time", ct), (1, "risk", cr)]:
                lp = float(np.clip(pr["pref"][0] + pr["pref"][1] * z[i, col], *a.BOUNDS[task][0]))
                lb = float(np.clip(rng.normal(pr["beta"][0], pr["beta"][1]), *a.BOUNDS[task][1]))
                params = dict(log_preference=lp, beta=np.exp(lb), boundary=float(np.exp(rng.normal(0, .35))),
                              t0=float(rng.uniform(0.2, 1.0)))
                frame = templates[(pid, task)].copy()
                y, rt = simulate(frame, task, params, t0_upper(frame), rng)
                frame = frame.assign(y=y, rt=rt)
                fit = fit_ddm(frame, task, selected[task], priors_for(task, "full_refit_priors"),
                              t0_upper(frame), lp, lb)
                truth[task] = params
                records.append(dict(target=target, simulated_id=i, task=task, template=pid,
                                    truth_log_pref=lp, true_log_beta=lb, true_a=params["boundary"],
                                    true_t0=params["t0"], **fit))
        wide = pd.DataFrame([r for r in records if r["target"] == target and r.get("success", False)])
        recovered = a.rho(wide[wide.task.eq("time")].set_index("simulated_id").log_preference,
                          wide[wide.task.eq("risk")].set_index("simulated_id").log_preference)
        true_r = a.rho(wide[wide.task.eq("time")].set_index("simulated_id").truth_log_pref,
                       wide[wide.task.eq("risk")].set_index("simulated_id").truth_log_pref)
        correlations.append(dict(target=target, truth_rho=true_r, recovered_rho=recovered,
                                 n_pairs=len(wide) // 2))
        print("Recovery target", target, flush=True)
    rec = pd.DataFrame(records)
    save(rec, "recovery_fits")
    summary = []
    for task, g in rec.groupby("task"):
        good = g[g.success.fillna(False).astype(bool)]
        summary.append(dict(task=task, n=len(good), failures=int((~g.success).sum()),
                            rank_logpref=a.rho(good.truth_log_pref, good.log_preference),
                            rmse_logpref=float(np.sqrt(np.mean((good.truth_log_pref - good.log_preference) ** 2))),
                            rank_a=a.rho(good.true_a, good.boundary),
                            rank_t0=a.rho(good.true_t0, good.t0),
                            median_a=float(good.boundary.median()), median_t0=float(good.t0.median())))
    save(pd.DataFrame(summary), "recovery_summary")
    save(pd.DataFrame(correlations), "recovery_association")
    return pd.DataFrame(summary), pd.DataFrame(correlations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["audit", "tune", "compare", "association", "recovery", "all"])
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--limit", type=int, help="Random participant subset for a smoke run")
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    global OUT
    OUT = out
    config = dict(status="running", seed=SEED, grid=GRID, single_click_only=True,
                  rt_window=[0.3, 10.0], density="Wiener first-passage, z=0.5, diffusion=1, "
                  "drift=beta*dV/a, series K=%d" % K_TERMS,
                  regularization="pref/beta priors from v2 training side; a,t0 weak priors",
                  python=sys.version, platform=platform.platform(),
                  versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=a.scipy.__version__),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    manifest = out / "config.json"
    a.write_json(manifest, config)
    try:
        global v2_fits
        v2_fits = pd.read_csv(V2 / "outer_training_fits.csv")
        v2_fits = v2_fits[v2_fits.model.eq("regularized")]
        data, single, eval_pids, counts, audit_df, audit = load()
        if args.limit:
            eval_pids = list(np.random.default_rng(SEED).choice(eval_pids, min(args.limit, len(eval_pids)),
                                                                replace=False))
            config["limit"] = args.limit
        audit_info = stage_audit(data, single, eval_pids, counts, audit_df, audit)
        config.update(audit_info)
        a.write_json(manifest, config)
        if args.stage in ["tune", "all"]:
            selected, _ = stage_tune(single, eval_pids)
            config["selected_strength"] = selected
            a.write_json(manifest, config)
        else:
            selected = {t: 8.0 for t in ["time", "risk"]}
        if args.stage in ["compare", "all"]:
            stage_compare(single, eval_pids, selected)
        if args.stage in ["association", "all"]:
            stage_association(single, eval_pids, selected)
        if args.stage in ["recovery", "all"]:
            stage_recovery(single, eval_pids, selected)
        config["status"] = "completed"
    except Exception as exc:
        config.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        config["finished_utc"] = datetime.now(timezone.utc).isoformat()
        a.write_json(manifest, config)
    print("Outputs:", out.resolve(), flush=True)


if __name__ == "__main__":
    main()
