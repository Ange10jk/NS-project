"""Check saved results and recover only the manifest after the final JSON write failed."""

import hashlib
import json
import sys

sys.dont_write_bytecode = True
from validate import HERE, OLD, a, fit, logits, loss, np, pd, prior, report_priors


def read(name):
    return pd.read_csv(HERE / f"{name}.csv")


def check_optimizer():
    data, _, _ = a.load_data()
    for task, task_data in data.groupby("task"):
        for _, frame in list(task_data.groupby("participant_id"))[:4]:
            reference = a.fit_model(frame, task)
            candidate = fit(frame, task)
            np.testing.assert_allclose(reference["nll"], loss(logits(frame, task, candidate), frame.y).sum(),
                                       atol=1e-7)
            constant = frame.assign(y=1)
            center = np.array([-4, 1] if task == "time" else [0, 1])
            original = fit(constant, task)
            regularized = fit(constant, task, 8, center, np.ones(2))
            parameters = lambda f: np.array([f["log_preference"], np.log(f["beta"])])
            assert np.linalg.norm(parameters(regularized) - center) < np.linalg.norm(parameters(original) - center)
    np.testing.assert_array_equal(loss(np.array([1000., -1000.]), np.array([0, 1])), [1000., 1000.])


def main():
    path = HERE / "config.json"
    config = json.loads(path.read_text())
    split, predictions = read("split"), read("outer_predictions")
    old_predictions = pd.read_csv(OLD / "heldout_predictions.csv")
    assert len(split) == 126091 and split.source_row.is_unique
    assert predictions.source_row.is_unique
    assert set(split.loc[split.split.eq("test"), "source_row"]) == set(predictions.source_row)
    assert not set(predictions.source_row) & set(old_predictions.source_row)
    inner = read("inner_scores")
    winners = inner[inner.strength.gt(0)].groupby(["task", "strength"]).score.mean().groupby("task").idxmin()
    assert {t: s for t, s in winners} == config["selected_strength"]
    scores = read("outer_participant_scores")
    recomputed = predictions.groupby(["participant_id", "task", "source_block"])[
        ["old", "regularized", "baseline"]].mean().reset_index()
    pd.testing.assert_frame_equal(recomputed, scores)
    assert len(scores) == 2098 and len(read("outer_comparison")) == 18
    new = read("regularized_full_parameters")
    assoc = read("full_association")
    assert len(new) == 2098 and new.success.all()
    wide = new.pivot(index="participant_id", columns="task", values="log_preference")
    np.testing.assert_allclose(a.rho(wide.time, wide.risk),
                               assoc.query("model == 'regularized' and n == 1049").rho.iloc[0])
    recovery = read("recovery_fits")
    assert len(recovery) == 3 * 6 * 80 * 2 * 2
    assert len(read("recovery_association")) == 36 and len(read("recovery_summary")) == 4
    assert (HERE / "outer_loss_distribution.png").stat().st_size > 0
    check_optimizer()
    if config["status"] == "running" and "historical_max_replay_loss_difference" in config:
        def parameters(frame):
            return report_priors({t: prior(g.to_dict("records")) for t, g in frame.groupby("task")})
        training = read("outer_training_fits").query("model == 'old'")
        reference = pd.read_csv(OLD / "parameters.csv")
        config.update(status="completed", outer_priors=parameters(training),
                      full_refit_priors=parameters(reference),
                      manifest_recovery="All numerical outputs were already saved. Final JSON serialization failed on NumPy prior arrays; verified outputs and restored prior values from recorded fits.",
                      serialization_fix_code_sha256=hashlib.sha256((HERE / "validate.py").read_bytes()).hexdigest())
        a.write_json(path, config)
    print("Verified split, tuning, outer scores, association, recovery, and manifest.")


if __name__ == "__main__":
    main()
