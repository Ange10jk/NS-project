"""Screen Guo et al. public choice data using the agreed scheme-3 criteria."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "raw_combined_choices.csv"
EXPECTED_HASH = "66cfe601bc66b8c6c47e18bdfbead2f807f39f409af2f9e59b59d6e893b16f90"


def describe(values):
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "mean": statistics.mean(ordered),
        "max": ordered[-1],
        "distribution": dict(sorted(Counter(ordered).items())),
    }


def write_csv(name, fields, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED_HASH
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        original_fields = reader.fieldnames
        rows = list(reader)

    with (ROOT / "trial_guide_v1.csv").open(encoding="utf-8-sig", newline="") as stream:
        guide = {row["Name_Qualtrics_trial"]: row for row in csv.DictReader(stream)}

    subjects = defaultdict(list)
    source_block = 1
    previous_index = None
    boundaries = []
    for source_row, row in enumerate(rows, start=2):
        original_index = int(row[""])
        if previous_index is not None and original_index < previous_index:
            source_block += 1
            boundaries.append(source_row)
        participant_id = f"block{source_block}_sub{row['sub_num']}"
        row["participant_id"] = participant_id
        row["source_block"] = source_block
        row["source_row"] = source_row
        row["task"] = {"1": "time", "0": "risk"}[row["itc_risk"]]
        assert guide[row["pic"]]["Block_type"] == {"time": "D", "risk": "P"}[row["task"]]
        assert (row["catch_pro"] == "1") == (float(row["reward"]) == 5)
        assert (row["amb_ex"] == "1") == (guide[row["pic"]]["Trial_type"] == "ex")
        assert row["choice"] in {"1", "2"}
        assert math.isfinite(float(row["rt"]))
        subjects[participant_id].append(row)
        previous_index = original_index

    # Choice 1 is the constant EUR 5 option. Score all 14 catch trials before
    # filtering task conditions or RTs. Public precomputed flags are not reused.
    errors = {}
    for participant_id, records in subjects.items():
        assert len(records) == 196
        assert len({row["pic"] for row in records}) == 196
        checks = [row for row in records if row["catch_pro"] == "1"]
        assert len(checks) == 14
        errors[participant_id] = sum(row["choice"] == "2" for row in checks)

    passing = {participant_id for participant_id, count in errors.items() if count < 2}
    after_subject = [row for row in rows if row["participant_id"] in passing]
    exact = [row for row in after_subject if row["amb_ex"] == "1" and row["catch_pro"] == "2"]
    assert all(float(row["amb"]) == 0 for row in exact)
    assert len(exact) == len(passing) * 126
    filtered = [row for row in exact if 0.3 <= float(row["rt"]) <= 10.0]

    kept_counts = Counter((row["participant_id"], row["task"]) for row in filtered)
    exact_counts = Counter((row["participant_id"], row["task"]) for row in exact)
    stats_rows = []
    for participant_id, records in subjects.items():
        stats_rows.append({
            "participant_id": participant_id,
            "source_block": records[0]["source_block"],
            "original_sub_num": records[0]["sub_num"],
            "catch_trials": 14,
            "catch_errors": errors[participant_id],
            "passes_catch_rule": int(participant_id in passing),
            "time_before_rt": exact_counts[participant_id, "time"],
            "risk_before_rt": exact_counts[participant_id, "risk"],
            "time_retained": kept_counts[participant_id, "time"],
            "risk_retained": kept_counts[participant_id, "risk"],
        })

    output_fields = ["participant_id", "source_block", "source_row", "task"] + original_fields
    write_csv("filtered_exact_choices.csv", output_fields, filtered)
    write_csv("participant_screening_counts.csv", list(stats_rows[0]), stats_rows)

    present = {row["participant_id"] for row in filtered}
    paired = {participant_id for participant_id in passing if all(kept_counts[participant_id, task] > 0 for task in ["time", "risk"])}
    task_totals = Counter(row["task"] for row in filtered)
    summary = {
        "source_url": "https://osf.io/download/3bzg2/",
        "source_sha256": EXPECTED_HASH,
        "participant_identity": "Combine source block (detected by reset of original CSV index) with sub_num; sub_num alone is not globally unique.",
        "source_block_start_csv_rows": [2] + boundaries,
        "source_block_subject_counts": dict(Counter(records[0]["source_block"] for records in subjects.values())),
        "raw_rows": len(rows),
        "raw_participant_records": len(subjects),
        "catch_error_distribution": dict(sorted(Counter(errors.values()).items())),
        "excluded_participants_catch_errors_ge_2": len(subjects) - len(passing),
        "participants_passing_catch_rule": len(passing),
        "rows_after_subject_filter": len(after_subject),
        "exact_noncatch_rows_before_rt": len(exact),
        "removed_rt_below_0_3": sum(float(row["rt"]) < 0.3 for row in exact),
        "removed_rt_above_10": sum(float(row["rt"]) > 10 for row in exact),
        "retained_rows": len(filtered),
        "participants_with_retained_trials": len(present),
        "participants_with_both_tasks": len(paired),
        "task_totals": dict(task_totals),
        "per_subject_retained_counts_among_catch_passers": {
            task: describe([kept_counts[participant_id, task] for participant_id in passing])
            for task in ["time", "risk"]
        },
        "rules": [
            "Exclude entire participant when >=2 of all 14 catch trials choose variable option (choice=2).",
            "Keep exact conditions (amb_ex=1) and ordinary trials (catch_pro=2).",
            "Keep RT in inclusive interval [0.3, 10] seconds.",
            "No additional DDM participant exclusions or minimum-trial threshold are applied.",
        ],
        "source_discrepancies": [
            "Public combined file has 1129 participant records; paper reports recruitment of 1128.",
            "Each public participant has 196 rows; the two guides identify 14 omitted zero-width ambiguity trials out of the 210 formal trials. All 14 catch trials and 126 ordinary exact trials remain.",
            "Paper reports 36 catch-rule exclusions; this script independently recomputes the agreed >=2-error rule from current public rows.",
        ],
    }
    assert sum(task_totals.values()) == len(filtered)
    assert sum(row["time_retained"] + row["risk_retained"] for row in stats_rows) == len(filtered)
    assert all(row["participant_id"] in passing for row in filtered)
    (ROOT / "filtering_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = dict(summary)
    compact["per_subject_retained_counts_among_catch_passers"] = {
        task: {key: value for key, value in counts.items() if key != "distribution"}
        for task, counts in summary["per_subject_retained_counts_among_catch_passers"].items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
