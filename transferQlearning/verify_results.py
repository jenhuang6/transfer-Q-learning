"""Verify archived estimates using only Python's standard library. Never import a learner."""
from collections import defaultdict
import csv
import hashlib
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METHODS = ["Target-only DQN", "Direct Pooling", "All-Source Correction", "Original Local Selection"]


def rows(folder, table):
    with (RESULTS / folder / (table + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    if not isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Mismatch: {a} vs {b}")


def check_files():
    for line in (ROOT / "checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive file changed: {name}")


def check_simulation():
    sim = "simulation"
    data = rows(sim, "per_seed")
    values = {(r["setting"], r["n_target"], r["seed"], r["method"]): float(r["greedy_return"]) for r in data}
    assert len(data) == len(values) == 960
    assert len({r["model_sha256"] for r in data if r["method"] == "target"}) == 60
    for r in data:
        k = r["setting"], r["n_target"], r["seed"]
        delta = values[k + (r["method"],)] - values[k + ("target",)]
        close(delta, r["delta_target"])
        close(max(-delta, 0), r["downside"])
        close(int(delta < -1e-12), r["negative_transfer"])
    pairs = rows(sim, "paired_per_seed")
    assert len(pairs) == 960
    differences = {}
    for r in pairs:
        key = r["setting"], r["n_target"], r["seed"]
        delta = values[key + (r["method"],)] - values[key + (r["reference"],)]
        close(delta, r["return_difference"])
        differences[key + (r["method"], r["reference"])] = delta
    stages = defaultdict(dict)
    for r in rows(sim, "stage_paired_per_seed"):
        key = r["setting"], r["n_target"], r["seed"], r["method"], r["reference"]
        stages[key][int(r["stage"])] = float(r["decision_loss_difference"])
    assert stages.keys() == differences.keys() and len(stages) == 960
    for key, losses in stages.items():
        assert set(losses) == set(range(1, 11))
        close(sum(.95 ** (h - 1) * d for h, d in losses.items()), -differences[key])
    for records, table, keys in [(data, "summary", ["setting", "n_target", "method"]),
                                 (pairs, "paired_summary", ["setting", "n_target", "method", "reference"])]:
        grouped = defaultdict(list)
        for r in records:
            grouped[tuple(r[k] for k in keys)].append(r)
        for r in rows(sim, table):
            group = grouped[tuple(r[k] for k in keys)]
            assert {int(x["seed"]) for x in group} == set(range(38000, 38015))
            vals = [float(x[r["metric"]]) for x in group]
            avg, se = mean(vals), stdev(vals) / sqrt(15)
            close(r["mean"], avg)
            close(r["mcse"], se)
            if r["interval"] == "Wilson":
                z = 1.959963984540054
                center = (avg + z*z/30) / (1 + z*z/15)
                half = z * sqrt(avg*(1-avg)/15 + z*z/900) / (1 + z*z/15)
            else:
                center, half = avg, 2.1447866879169273 * se  # t(14), 97.5th percentile
            close(r["lower95"], center - half)
            close(r["upper95"], center + half)
            if (r["metric"] == "return_difference" and
                (r["setting"], r["n_target"], r["method"], r["reference"]) in
                {("composition_0", "1000", "corrected", "raw"), ("composition_25", "50", "local", "corrected")}):
                print(r["setting"], r["n_target"], r["method"], "-", r["reference"],
                      f"{avg:+.3f} [{center-half:+.3f}, {center+half:+.3f}]")
    bor = [r for r in rows(sim, "borrowing_per_seed")
           if r["setting"] == "composition_25" and r["n_target"] == "50"]
    assert len(bor) == 15
    print("Compatible replay mass:", round(mean(float(r["compatible_share"]) for r in bor), 3))


def check_application(folder):
    runs = rows(folder, "per_run_returns")
    values = {(r["target"], r["pool"], r["budget"], r["seed"], r["method"]):
              float(r["discounted_return"]) for r in runs}
    assert len(values) == len(runs) == 144
    assert all(int(r["scenarios"]) == (256 if folder == "inventory_management" else 77) for r in runs)
    cells = rows(folder, "paired_improvements")
    assert len(cells) == 72
    for r in cells:
        key = r["target"], r["pool"], r["budget"]
        vals = []
        for seed in ("71101", "71102", "71103"):
            d = values[key + (seed, r["method"])] - values[key + (seed, r["reference"])]
            close(d, r["seed_" + seed])
            vals.append(d)
        close(mean(vals), r["mean"])
        close(stdev(vals)/sqrt(3), r["seed_mcse"])
    for r in rows(folder, "negative_transfer"):
        key = r["target"], r["pool"], r["budget"]
        delta = [values[key + (s, r["method"])] - values[key + (s, METHODS[0])]
                 for s in ("71101", "71102", "71103")]
        close(mean(max(-d, 0) for d in delta), r["mean_downside"])
        close(sum(d < -1e-10 for d in delta), r["negative_seeds"])
    local = [r for r in cells if r["method"] == METHODS[3] and r["reference"] == METHODS[2]]
    assert len(local) == 12
    print(folder, "Local > Correction:", sum(float(r["mean"]) > 0 for r in local), "/ 12")
    if folder == "inventory_management":
        for pool in ["mixed", "similar"]:
            for n in ["60", "120"]:
                print(pool, n, *[f"{mean(v for (t,p,b,s,m),v in values.items() if (p,b,m)==(pool,n,method)):.3f}"
                                 for method in METHODS])
    else:
        assert sum(int(r["identical_panel_seeds"]) for r in local) == 34
        for t in ["2","6","12"]:
            print(t, *[f"{mean(float(r['mean']) for r in cells if r['target']==t and r['method']==METHODS[3] and r['reference']==ref):+.6f}"
                       for ref in [METHODS[0], METHODS[2]]],
                  sum(int(r["identical_panel_seeds"]) for r in local if r["target"] == t), "/ 12")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    check_files()
    check_simulation()
    check_application("inventory_management")
    check_application("battery_control")
    print("Verified archived files, paired returns, uncertainty summaries and stage identities.")
