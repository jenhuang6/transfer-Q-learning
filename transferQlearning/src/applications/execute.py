"""Run each target, budget and seed once. Paired pools share their target fit."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys
from run_benchmark import ROOT, P, TARGETS, run_job, setup
from core import sha
import analyze  # Check the result summarizer dependencies before training.


def main(kind, mode):
    jobs = []
    for target in TARGETS[kind]:
        name = f"{kind}:{target}"
        folder = ROOT / "experiments" / f"{kind}_{target}"
        spec = json.loads((folder / "frozen.json").read_text())
        gates = json.loads((folder / "gates_revised.json").read_text())
        assert spec["target"] == target and set(spec["pools"]) == {"mixed", "similar"}
        for pool, sources in spec["pools"].items():
            assert len(set(sources)) == 4 and target not in sources
            for budget in spec["budgets"]:
                gate = gates[f"{pool}_{budget}"]
                assert gate["passed"] and gate["actual"] == budget
        jobs.extend(product([name], spec["budgets"], P["seeds"]))
    assert len(jobs) == 18
    if mode == "--check":
        return
    adapter, cache, _, _ = setup(jobs[0][0])
    adapter.collect()
    for target in TARGETS[kind]:
        spec = json.loads((ROOT / "experiments" / f"{kind}_{target}/frozen.json").read_text())
        for domain, expected in spec["file_hashes"].items():
            if sha(cache / f"{domain}.npz") != expected:
                raise ValueError(f"Offline buffer differs from the archived input for {domain}. "
                                 "Check the raw data, Python and NumPy versions.")
    with ProcessPoolExecutor(max_workers=int(mode)) as executor:
        futures = [executor.submit(run_job, *job) for job in jobs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main(*sys.argv[1:])
