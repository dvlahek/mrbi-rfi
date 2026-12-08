"""Check arithmetic in the released revision summaries (no model execution)."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = read("revision_primary.csv")
    # tu nek budget ostane isti za sve usporedbe
    assert len(rows) == 8
    for row in rows:
        assert int(row["budget"]) == 10
        assert sum(int(row[k]) for k in ("improved", "worse", "ties")) == int(row["n"])
        assert float(row["ci_low"]) <= float(row["reduction_pct"]) <= float(row["ci_high"])
    primary = [r for r in rows if r["comparator"] == "static correction"]
    assert len(primary) == 4
    assert all(float(r["reduction_pct"]) >= 5 and float(r["ci_low"]) > 0 for r in primary)
    for r in primary:
        print(r["dataset"], r["variant"], r["reduction_pct"])
    # same training lenght for each method; calibration stays separate
    train = read("revision_finetuning.csv")
    assert len(train) == 6 and all(int(r["steps"]) == 1000 for r in train)
    methods = ("zero", "Learned2", "RFI-pw")
    fields = ("mean_solve_calls", "train_target_success", "top1", "top5",
              "train_seconds", "total_seconds", "training_map_sample_calls",
              "total_map_sample_calls")
    for method in methods:
        selected = [r for r in train if r["method"] == method]
        assert {int(r["seed"]) for r in selected} == {1, 2}
        print(method, {k: mean(float(r[k]) for r in selected) for k in fields})
    print("Summary checks completed; paired statistics require the original observations.")


if __name__ == "__main__":
    main()
