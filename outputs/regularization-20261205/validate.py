"""Nested validation of Gaussian penalties on log preference and log beta."""

from pathlib import Path
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent.parent))
import analysis as a

OLD = HERE.parent / "full-sample-20261204"
SEED = 20261205
GRID = [0., .5, 2., 8.]
KEYS = ["amount_b", "delay_b", "prob_b", "loss_b"]


def save(frame, name):
    a.csv(frame, HERE / f"{name}.csv")


def loss(z, y):
    return np.logaddexp(0, np.where(y == 1, -z, z))


def logits(frame, task, fit):
    return fit["beta"] * a.value_difference(frame, task, fit["log_preference"])[0]


def fit(frame, task, strength=0, center=None, scale=None):
    y = frame.y.to_numpy()
    amount = frame.amount_b.to_numpy() / a.AMOUNT_SCALE
    delay = frame.delay_b.to_numpy()
    prob = frame.prob_b.to_numpy()
    log_amount = np.log(amount)
    precision = strength / scale**2 if strength else np.zeros(2)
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
        gradient = np.array([np.sum(residual * beta * derivative), np.sum(residual * z)])
        return nll + .5 * np.dot(precision, offset**2), gradient + precision * offset

    levels = [-6., -3., 0.] if task == "time" else np.log([.25, .75, 1.5])
    starts = [[x, b] for x in levels for b in [-1., 1.5]]
    results = [minimize(objective, start, jac=True, method="L-BFGS-B", bounds=a.BOUNDS[task])
               for start in starts]
    finite = [r for r in results if np.isfinite(r.fun) and np.isfinite(r.x).all()]
    best = min([r for r in finite if r.success] or finite, key=lambda r: r.fun)
    limits = np.asarray(a.BOUNDS[task])
    relative = (best.x - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    return dict(log_preference=best.x[0], preference=np.exp(best.x[0]), beta=np.exp(best.x[1]),
                success=best.success, preference_boundary=not .01 <= relative[0] <= .99,
                beta_boundary=not .01 <= relative[1] <= .99, beta_upper=relative[1] > .99,
                beta_lower=relative[1] < .01, constant_choice=np.unique(y).size == 1,
                train_n=len(y), train_variable_rate=y.mean())


def prior(records):
    values = np.array([[r["log_preference"], np.log(r["beta"])] for r in records if r["success"]])
    centre = np.median(values, axis=0)
    # Robust scale with floors fixed before evaluation.
    return centre, np.maximum(1.4826 * np.median(abs(values - centre), axis=0), [.25, .35])


def report_priors(priors):
    return {task: {"center": center.tolist(), "scale": scale.tolist()}
            for task, (center, scale) in priors.items()}


def tag(job, result):
    return dict(participant_id=job["pid"], task=job["task"], source_block=job["source"], **result)


def train_jobs(jobs, split, label):
    fitted = []
    for i, job in enumerate(jobs):
        fitted.append(fit(job[split], job["task"]))
        if (i + 1) % 500 == 0:
            print(label, i + 1, flush=True)
    return fitted


def condition_keys(frame):
    return set(frame[KEYS].itertuples(index=False, name=None))


def make_jobs(data, historical):
    old_rows = set(historical.source_row)
    jobs = []
    for i, ((pid, task), frame) in enumerate(data.groupby(["participant_id", "task"], sort=True)):
        old_test = frame[frame.source_row.isin(old_rows)]
        old_train = frame[~frame.source_row.isin(old_rows)]
        _, test = a.grouped_split(old_train, SEED + i)
        train = frame[~frame.source_row.isin(test.source_row)]
        inner_train, inner_test = a.grouped_split(train, SEED + 10000 + i)
        assert not condition_keys(train) & condition_keys(test)
        assert not condition_keys(old_test) & condition_keys(test)
        assert not condition_keys(inner_train) & condition_keys(inner_test)
        assert set(inner_train.source_row) | set(inner_test.source_row) == set(train.source_row)
        jobs.append(dict(pid=pid, task=task, source=int(frame.source_block.iloc[0]), full=frame,
                         old_train=old_train, old_test=old_test, train=train, test=test,
                         inner_train=inner_train, inner_test=inner_test))
    return jobs


def diagnose(jobs, historical):
    fits = train_jobs(jobs, "old_train", "historical replay")
    tagged = pd.DataFrame([tag(j, f) for j, f in zip(jobs, fits)])
    replay = pd.concat([pd.DataFrame({"source_row": j["old_test"].source_row,
                                     "replay_loss": loss(logits(j["old_test"], j["task"], f),
                                                         j["old_test"].y)})
                        for j, f in zip(jobs, fits)])
    trials = historical.merge(replay, on="source_row", validate="one_to_one")
    assert len(trials) == len(historical)
    diff = abs(trials.model_log_loss - trials.replay_loss)
    # The array-only optimizer can choose numerically equivalent starts.
    assert diff.max() < .02, diff.max()
    trials = trials.merge(tagged, on=["participant_id", "task", "source_block"], validate="many_to_one")
    trials["p_observed_choice"] = np.where(trials.y.eq(1), trials.predicted, 1 - trials.predicted)
    trials["extreme"] = trials.model_log_loss.ge(np.log(100))
    trials["excess_loss"] = trials.model_log_loss - trials.baseline_log_loss
    people = trials.groupby(["participant_id", "task", "source_block"], as_index=False).agg(
        heldout_n=("y", "size"), extreme_n=("extreme", "sum"), mean_loss=("model_log_loss", "mean"),
        max_loss=("model_log_loss", "max"), mean_excess=("excess_loss", "mean"))
    people = people.merge(tagged, on=["participant_id", "task", "source_block"], validate="one_to_one")
    save(people.sort_values("mean_excess", ascending=False), "historical_participants")
    save(trials[trials.extreme].sort_values("model_log_loss", ascending=False), "historical_extreme_trials")
    rows = []
    for task, group in trials.groupby("task"):
        for flag, subset in [("all", group), ("constant", group[group.constant_choice]),
                             ("not_constant", group[~group.constant_choice]),
                             ("beta_upper", group[group.beta_upper]), ("not_beta_upper", group[~group.beta_upper]),
                             ("beta_lower", group[group.beta_lower]),
                             ("constant_and_upper", group[group.constant_choice & group.beta_upper])]:
            extreme = subset[subset.extreme]
            rows.append(dict(task=task, flag=flag, trials=len(subset), people=subset.participant_id.nunique(),
                             extreme_trials=len(extreme), people_with_extreme=extreme.participant_id.nunique(),
                             extreme_loss=extreme.model_log_loss.sum(), total_loss=subset.model_log_loss.sum(),
                             extreme_excess=extreme.excess_loss.sum(), total_excess=subset.excess_loss.sum()))
    save(pd.DataFrame(rows), "historical_error_summary")
    print("Historical loss replay max absolute difference", diff.max(), flush=True)
    return float(diff.max())


def tune(jobs):
    fits = train_jobs(jobs, "inner_train", "inner reference")
    rows = []
    selected = {}
    for task in a.BOUNDS:
        entries = [(j, f) for j, f in zip(jobs, fits) if j["task"] == task]
        center, scale = prior([f for _, f in entries])
        for strength in GRID:
            for j, reference in entries:
                fitted = fit(j["inner_train"], task, strength, center, scale) if strength else reference
                v = j["inner_test"]
                rows.append(dict(task=task, participant_id=j["pid"], strength=strength,
                                 n=len(v), score=loss(logits(v, task, fitted), v.y).mean(),
                                 success=fitted["success"]))
            print("Inner candidate completed", task, strength, flush=True)
        summary = pd.DataFrame(rows).query("task == @task and strength > 0").groupby("strength").score.mean()
        selected[task] = float(summary.idxmin())
    save(pd.DataFrame(rows), "inner_scores")
    return selected


def compare(jobs, selected):
    old = train_jobs(jobs, "train", "outer reference")
    priors = {t: prior([f for j, f in zip(jobs, old) if j["task"] == t]) for t in a.BOUNDS}
    predictions, fits = [], []
    for i, (job, ref) in enumerate(zip(jobs, old)):
        task = job["task"]
        train, test = job["train"], job["test"]
        new = fit(train, task, selected[task], *priors[task])
        p = (train.y.sum() + .5) / (len(train) + 1)
        z_old, z_new = logits(test, task, ref), logits(test, task, new)
        block = test[["participant_id", "task", "source_block", "source_row", "y",
                      "amount_b", "delay_b", "prob_b"]].copy()
        block["old_p"] = expit(z_old)
        block["regularized_p"] = expit(z_new)
        block["baseline_p"] = p
        block["old"] = loss(z_old, test.y)
        block["regularized"] = loss(z_new, test.y)
        block["baseline"] = loss(np.log(p / (1 - p)), test.y)
        predictions.append(block)
        fits.extend([dict(model=m, **tag(job, f)) for m, f in [("old", ref), ("regularized", new)]])
        if (i + 1) % 500 == 0:
            print("Outer predictions", i + 1, flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    models = ["old", "regularized", "baseline"]
    people = pred.groupby(["participant_id", "task", "source_block"], as_index=False)[models].mean()
    save(pred, "outer_predictions")
    save(people, "outer_participant_scores")
    save(pd.DataFrame(fits), "outer_training_fits")
    rng = np.random.default_rng(SEED)
    rows = []
    for task, group in people.groupby("task"):
        result_groups = [("all", group)] + [(str(s), g) for s, g in group.groupby("source_block")]
        for source, part in result_groups:
            trials = pred[pred.participant_id.isin(part.participant_id) & pred.task.eq(task)]
            indices = rng.integers(0, len(part), (2000, len(part)))
            for model, reference in [("old", "baseline"), ("regularized", "baseline"),
                                     ("regularized", "old")]:
                d = (part[model] - part[reference]).to_numpy()
                low, high = np.quantile(d[indices].mean(axis=1), [.025, .975])
                rows.append(dict(task=task, source=source, model=model, reference=reference,
                                 n=len(part), test_trials=len(trials), mean=part[model].mean(),
                                 reference_mean=part[reference].mean(), difference=d.mean(),
                                 ci_low=low, ci_high=high, fraction_better=(d < 0).mean(),
                                 extreme_trials=trials[model].ge(np.log(100)).sum()))
    save(pd.DataFrame(rows), "outer_comparison")
    return priors, people


def full_association(jobs, selected):
    reference = pd.read_csv(OLD / "parameters.csv")
    lookup = reference.set_index(["participant_id", "task"])
    priors = {t: prior(reference[reference.task.eq(t)].to_dict("records")) for t in a.BOUNDS}
    records = [tag(j, fit(j["full"], j["task"], selected[j["task"]], *priors[j["task"]])) for j in jobs]
    regularized = pd.DataFrame(records)
    tables = []
    for model, frame in [("old", reference), ("regularized", regularized)]:
        paired, assoc = a.association(frame, SEED, 2000)
        assoc["model"] = model
        tables.append(assoc)
        save(paired, f"paired_{model}")
    assert len(lookup) == len(regularized)
    save(regularized, "regularized_full_parameters")
    save(pd.concat(tables), "full_association")
    return priors


def recovery(jobs, selected, priors):
    rng = np.random.default_rng(SEED + 20000)
    people = sorted({j["pid"] for j in jobs})
    templates = {(j["pid"], j["task"]): j["full"] for j in jobs}
    rows = []
    for target in [-.5, 0., .5]:
        latent = 2 * np.sin(np.pi * target / 6)
        for rep in range(6):
            z = rng.multivariate_normal([0, 0], [[1, latent], [latent, 1]], size=80)
            for i, pid in enumerate(rng.choice(people, len(z), replace=True)):
                for col, task in enumerate(["time", "risk"]):
                    center, scale = priors[task]
                    log_pref = np.clip(center[0] + scale[0] * z[i, col], *a.BOUNDS[task][0])
                    log_beta = np.clip(rng.normal(center[1], 1.4), *a.BOUNDS[task][1])
                    frame = templates[pid, task].copy()
                    theta = dict(log_preference=log_pref, beta=np.exp(log_beta))
                    frame["y"] = rng.binomial(1, expit(logits(frame, task, theta)))
                    for model, strength in [("old", 0.), ("regularized", selected[task])]:
                        f = fit(frame, task, strength, center, scale)
                        rows.append(dict(target=target, replicate=rep, simulated_id=i, task=task,
                                         model=model, truth=log_pref, true_log_beta=log_beta, **f))
        print("Recovery completed", target, flush=True)
    df = pd.DataFrame(rows)
    save(df, "recovery_fits")
    ranks, correlations = [], []
    for (model, task), g in df.groupby(["model", "task"]):
        ranks.append(dict(model=model, task=task, n=len(g), failures=(~g.success).sum(),
                          rho=a.rho(g.truth, g.log_preference),
                          log_rmse=np.sqrt(np.mean((g.truth-g.log_preference)**2)),
                          log_beta_rmse=np.sqrt(np.mean((g.true_log_beta-np.log(g.beta))**2))))
    for (target, rep, model), g in df.groupby(["target", "replicate", "model"]):
        wide = g.pivot(index="simulated_id", columns="task", values=["truth", "log_preference"])
        correlations.append(dict(target=target, replicate=rep, model=model,
                                 truth=a.rho(wide.truth.time, wide.truth.risk),
                                 recovered=a.rho(wide.log_preference.time, wide.log_preference.risk)))
    save(pd.DataFrame(ranks), "recovery_summary")
    save(pd.DataFrame(correlations), "recovery_association")


def figures(people):
    fig, axes = a.plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (task, part) in zip(axes, people.groupby("task")):
        for model, label in [("old", "Original"), ("regularized", "Regularized"), ("baseline", "Baseline")]:
            ax.plot(np.sort(part[model]), np.arange(1, len(part) + 1) / len(part), label=label)
        ax.set_xscale("symlog", linthresh=1.)
        ax.set(xlim=(0, None), xlabel="Mean held-out log loss per participant", title=task.capitalize())
    axes[0].set_ylabel("Cumulative fraction of participants")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(HERE / "outer_loss_distribution.png", dpi=180)
    a.plt.close(fig)


def main():
    config = dict(status="running", seed=SEED, strength_grid=GRID, penalty_scale_floors=[.25, .35],
                  bootstrap=2000, recovery_repeats=6, recovery_n=80, python=sys.version,
                  platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
                  scipy=a.scipy.__version__, matplotlib=a.matplotlib.__version__,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  analysis_sha256=hashlib.sha256(Path(a.__file__).read_bytes()).hexdigest())
    manifest = HERE / "config.json"
    if manifest.exists():
        raise FileExistsError("Use a fresh run directory to preserve previous results.")
    a.write_json(manifest, config)
    try:
        assert config["analysis_sha256"] == json.loads((OLD / "manifest.json").read_text())["analysis_sha256"]
        data, _, audit = a.load_data()
        historical = pd.read_csv(OLD / "heldout_predictions.csv")
        jobs = make_jobs(data, historical)
        config.update(audit=audit, participants=data.participant_id.nunique(), trials=len(data))
        split = pd.concat([j[k][["source_row"]].assign(split=k) for j in jobs
                           for k in ["inner_train", "inner_test", "test"]], ignore_index=True)
        assert len(split) == len(data) and split.source_row.is_unique
        save(split, "split")
        config["historical_max_replay_loss_difference"] = diagnose(jobs, historical)
        selected = tune(jobs)
        config["selected_strength"] = selected
        a.write_json(manifest, config)
        outer_priors, people = compare(jobs, selected)
        full_priors = full_association(jobs, selected)
        config.update(outer_priors=report_priors(outer_priors), full_refit_priors=report_priors(full_priors))
        figures(people)
        recovery(jobs, selected, full_priors)
        config["status"] = "completed"
    except Exception as e:
        config.update(status="failed", error=repr(e))
        raise
    finally:
        a.write_json(manifest, config)


if __name__ == "__main__":
    main()
