"""Does the DDM association depend on shrinkage? Strength 8 on the full sample, strength 0 on a subset.

Unpenalized individual DDM fits are slow and unstable, so the zero-penalty check uses a fixed
random subset of 250 participants. Both are reported with explicit n.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import ddm

HERE = Path(__file__).resolve().parent


def run_strength(single, pids, v2, strength):
    recs = []
    for i, pid in enumerate(pids):
        for task in ["time", "risk"]:
            full = single[single.participant_id.eq(pid) & single.task.eq(task)]
            if len(full) < 5:
                continue
            ref = v2.loc[(pid, task)]
            fit = ddm.fit_ddm(full, task, strength, ddm.priors_for(task, "full_refit_priors"),
                              ddm.t0_upper(full), float(ref.log_preference), float(np.log(ref.beta)))
            if fit.get("success"):
                recs.append(dict(participant_id=pid, task=task, log_preference=fit["log_preference"],
                                 boundary=fit["boundary"], t0=fit["t0"]))
        if (i + 1) % 100 == 0:
            print("strength", strength, i + 1, "/", len(pids), flush=True)
    df = pd.DataFrame(recs)
    wide = df.pivot(index="participant_id", columns="task", values="log_preference").dropna()
    values = np.column_stack([wide["time"], np.exp(wide["risk"])])
    rng = np.random.default_rng(ddm.SEED)
    boot = [ddm.a.rho(*values[rng.integers(0, len(values), len(values))].T) for _ in range(2000)]
    boot = np.asarray([b for b in boot if np.isfinite(b)])
    return dict(strength=strength, n=len(values), rho=ddm.a.rho(*values.T),
                ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                median_boundary=float(df.boundary.median()), median_t0=float(df.t0.median()))


def main():
    data, single, eval_pids, *_ = ddm.load()
    v2 = pd.read_csv(ddm.V2 / "regularized_full_parameters.csv").set_index(["participant_id", "task"])
    subset = sorted(np.random.default_rng(ddm.SEED).choice(eval_pids, 250, replace=False))
    rows = [run_strength(single, eval_pids, v2, 8.0),
            run_strength(single, subset, v2, 0.0)]
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "association_strength_sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
