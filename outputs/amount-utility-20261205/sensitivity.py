"""Vary only the fixed amount exponent of the time model from round two."""

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "regularization-20261205"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REFERENCE))
import validate as v
from scipy.special import expit
from scipy.stats import rankdata

a, np, pd = v.a, v.np, v.pd
GAMMAS = [1., .5, .75, 1.25]
STRENGTH, SEED, REPEATS = 8., 20261206, 2000


def save(frame, name):
    a.csv(frame, HERE / (name + ".csv"))


def effective_amount(frame, gamma):
    # The unchanged time fitting code normalizes amount by EUR 5.
    # Encode utility via an equivalent effective amount, with raw inputs retained.
    return frame.assign(amount_b=a.AMOUNT_SCALE * (frame.amount_b / a.AMOUNT_SCALE) ** gamma)


def run_curve(groups, gamma, heldout_rows):
    jobs = []
    for (pid, source), raw in groups:
        full = effective_amount(raw, gamma)
        is_test = raw.source_row.isin(heldout_rows)
        train, test = full.loc[~is_test], full.loc[is_test]
        keys = ["amount_b", "delay_b", "prob_b", "loss_b"]
        assert not set(train[keys].itertuples(index=False, name=None)) & set(test[keys].itertuples(index=False, name=None))
        jobs.append((pid, source, full, train, test))
    train_refs = [v.fit(train, "time") for _, _, _, train, _ in jobs]
    full_refs = [v.fit(full, "time") for _, _, full, _, _ in jobs]
    outer_prior = v.prior(train_refs)
    full_prior = v.prior(full_refs)
    scores, predictions, fitted = [], [], []
    for pid, source, full, train, test in jobs:
        outer_fit = v.fit(train, "time", STRENGTH, *outer_prior)
        full_fit = v.fit(full, "time", STRENGTH, *full_prior)
        z = v.logits(test, "time", outer_fit)
        losses = v.loss(z, test.y)
        predictions.append(pd.DataFrame(dict(gamma=gamma, source_row=test.source_row,
                                             probability=expit(z), log_loss=losses)))
        scores.append(dict(gamma=gamma, participant_id=pid, source_block=source,
                           mean_loss=losses.mean(), outer_success=outer_fit["success"],
                           extreme_trials=(losses >= np.log(100)).sum()))
        fitted.append(dict(gamma=gamma, participant_id=pid, source_block=source, **full_fit))
    priors = {name: {"center": p[0].tolist(), "scale": p[1].tolist()}
              for name, p in [("outer", outer_prior), ("full", full_prior)]}
    return pd.DataFrame(scores), pd.concat(predictions), pd.DataFrame(fitted), priors


def check_linear(scores, predictions, fits):
    old_pred = pd.read_csv(REFERENCE / "outer_predictions.csv").query("task == 'time'")
    p = predictions.merge(old_pred, on="source_row", validate="one_to_one")
    assert len(p) == len(predictions) == len(old_pred) == 15751
    np.testing.assert_allclose(p.log_loss, p.regularized, atol=1e-5, rtol=0)
    np.testing.assert_allclose(scores.mean_loss.mean(), .23675188118102772, atol=1e-7)
    old = pd.read_csv(REFERENCE / "regularized_full_parameters.csv").query("task == 'time'")
    paired = fits.merge(old, on="participant_id", validate="one_to_one")
    assert len(paired) == len(fits) == len(old) == 1049
    np.testing.assert_allclose(paired.log_preference_x, paired.log_preference_y, atol=1e-5, rtol=0)
    return float(abs(p.log_loss - p.regularized).max())


def summary(scores, fits, risk):
    losses = scores.pivot(index="participant_id", columns="gamma", values="mean_loss")
    wide = fits.pivot(index="participant_id", columns="gamma", values="log_preference")
    wide = wide.join(risk.set_index("participant_id")[["source_block", "alpha"]]).join(
        losses.add_prefix("loss_"), validate="one_to_one")
    assert len(wide) == 1049 and wide.notna().all().all()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, g in [("all", wide), *list(wide.groupby("source_block"))]:
        indices = rng.integers(0, len(g), size=(REPEATS, len(g)))
        risk_rank = rankdata(g.alpha.to_numpy()[indices], axis=1)
        risk_rank -= risk_rank.mean(axis=1, keepdims=True)
        boot = {}
        for gamma in GAMMAS:
            rank = rankdata(g[gamma].to_numpy()[indices], axis=1)
            rank -= rank.mean(axis=1, keepdims=True)
            boot[gamma] = (rank * risk_rank).sum(axis=1) / np.sqrt(
                (rank**2).sum(axis=1) * (risk_rank**2).sum(axis=1))
        for gamma in GAMMAS:
            rho = a.rho(g[gamma], g.alpha)
            diff = g[f"loss_{gamma}"] - g["loss_1.0"]
            rho_ci = np.quantile(boot[gamma], [.025, .975])
            delta_ci = np.quantile(boot[gamma] - boot[1.], [.025, .975])
            loss_ci = np.quantile(diff.to_numpy()[indices].mean(axis=1), [.025, .975])
            rows.append(dict(source=name, n=len(g), gamma=gamma, mean_loss=g[f"loss_{gamma}"].mean(),
                             loss_delta=diff.mean(), loss_low=loss_ci[0], loss_high=loss_ci[1],
                             rho=rho, rho_low=rho_ci[0], rho_high=rho_ci[1],
                             rho_delta=rho-a.rho(g[1.], g.alpha), delta_low=delta_ci[0],
                             delta_high=delta_ci[1], rank_vs_linear=a.rho(g[gamma], g[1.])))
    save(pd.DataFrame(rows).sort_values(["gamma"]), "comparison")
    save(wide.reset_index(), "paired_preferences")
    return rows


def main():
    config = HERE / "config.json"
    assert not config.exists(), "Use a fresh directory"
    reference_config = json.loads((REFERENCE / "config.json").read_text(encoding="utf-8"))
    assert reference_config["status"] == "completed" and reference_config["selected_strength"]["time"] == STRENGTH
    files = [Path(__file__), Path(v.__file__), Path(a.__file__), REFERENCE / "split.csv",
             REFERENCE / "config.json", REFERENCE / "regularized_full_parameters.csv"]
    manifest = dict(status="running", gammas=GAMMAS, strength=STRENGTH, bootstrap=REPEATS,
                    seed=SEED, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                    scipy=a.scipy.__version__, sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    priors={})
    a.write_json(config, manifest)
    try:
        data, _, audit = a.load_data()
        manifest["data_audit"] = audit
        split = pd.read_csv(REFERENCE / "split.csv")
        assert split.source_row.is_unique and set(split.source_row) == set(data.source_row)
        heldout_rows = set(split.loc[split.split.eq("test"), "source_row"])
        groups = list(data[data.task.eq("time")].groupby(["participant_id", "source_block"], sort=True))
        risk = pd.read_csv(REFERENCE / "regularized_full_parameters.csv").query("task == 'risk'")
        assert risk.success.all() and risk.participant_id.is_unique and len(risk) == 1049
        risk = risk.rename(columns={"preference": "alpha"})
        runs = []
        for gamma in GAMMAS:
            scores, predictions, fits, priors = run_curve(groups, gamma, heldout_rows)
            assert fits.success.all() and scores.outer_success.all()
            if gamma == 1:
                manifest["linear_max_trial_loss_difference"] = check_linear(scores, predictions, fits)
            manifest["priors"][str(gamma)] = priors
            runs.append((scores, predictions, fits))
            print(f"gamma={gamma:g}, leave-out loss={scores.mean_loss.mean():.8f}", flush=True)
        scores, predictions, fits = (pd.concat(parts, ignore_index=True) for parts in zip(*runs))
        save(scores, "participant_scores")
        save(predictions, "heldout_predictions")
        save(fits, "full_time_parameters")
        results = summary(scores, fits, risk)
        linear = next(r for r in results if r["source"] == "all" and r["gamma"] == 1)
        # Re-estimated pooling centers can reorder nearly tied participants.
        np.testing.assert_allclose(linear["rho"], -.25799584843909007, atol=1e-5, rtol=0)
        manifest["status"] = "completed"
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        a.write_json(config, manifest)


if __name__ == "__main__":
    main()
