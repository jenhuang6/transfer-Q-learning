"""V10 trace diagnostics and paired scenario bootstrap for the three-seed validation."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from core import ROOT, P, dump, sha

DIRECTORY = ROOT / "experiments/m5_inventory"
MODELS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
METHODS = {"target":"Target-only DQN", "raw":"Direct Pooling",
           "corrected":"All-Source Correction", "local":"Original Local Selection"}
PAIRS = [("local","target"), ("local","raw"), ("local","corrected"),
         ("corrected","raw"), ("raw","target"), ("corrected","target")]


def read(path):
    return json.loads(path.read_text())


def write_csv(name, rows, directory=RESULTS):
    directory.mkdir(parents=True,exist_ok=True)
    path = directory / (name + ".csv")
    assert rows
    with path.with_suffix(".tmp").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def cluster_weights(scenarios, benchmark):
    # Same product draw and contiguous week draw for both fitted seeds and all arms.
    weeks,iw = np.unique([x["cluster"] for x in scenarios], return_inverse=True)
    products,ip = np.unique([x.get("product","building") for x in scenarios], return_inverse=True)
    width=4 if benchmark=="m5" else 7
    assert np.all(np.diff(weeks)==1)
    rng = np.random.default_rng(73621)
    n = 2000
    pr = rng.multinomial(len(products),np.full(len(products),1/len(products)),size=n)
    starts = rng.integers(len(weeks),size=(n,(len(weeks)+width-1)//width))
    wk = ((starts[:,:,None] + np.arange(width)) % len(weeks)).reshape(n,-1)[:,:len(weeks)]
    freq = np.array([np.bincount(row,minlength=len(weeks)) for row in wk])
    wt = freq[:,iw] * pr[:,ip]
    assert (wt.sum(axis=1)>0).all()
    return wt / wt.sum(axis=1,keepdims=True)


NUMERICAL_ZERO = 1.e-10

def numeric_delta(left, right):
    delta = left - right
    return np.where(np.abs(delta) <= NUMERICAL_ZERO, 0., delta)


def stats(values, wt):
    assert values.shape[0]==3 and np.isfinite(values).all()
    seed = values.mean(axis=1)
    ci = np.quantile(wt @ values.mean(axis=0),[.025,.975])
    return dict(mean=float(seed.mean()),seed_mcse=float(np.std(seed,ddof=1)/np.sqrt(len(seed))),
                scenario_lo95=float(ci[0]),scenario_hi95=float(ci[1]))


def diagnose(rr, cost, alloc, activity):
    factor=10 if rr["name"]=="m5" else 1
    key=rr["checkpoint"]; method=rr["method"]
    meta=read((MODELS/key).with_suffix(".json"))
    assert meta["sha"]==rr["sha"]==sha(MODELS/key) and meta["updates"]==30000
    trace=meta["trace"]
    with np.load(MODELS/key) as f:
        counts=f["usage"]; weights=f["weights"]
        assert len(trace)==len(weights)==150 and np.all(counts.sum(axis=(1,2))==200*64)
        assert all(np.isfinite(f[f'p{i}']).all() for i in range(6))
        assert np.min(weights,initial=0)>=0 and weights.sum(axis=2).max()<=.5000000001
    draw=np.sum([r["draw_stats"] for r in trace],axis=0)
    assert np.array_equal(draw[:,:,0].T,counts.sum(axis=0))
    base=dict(benchmark=rr["name"],target=rr["target"],pool=rr["pool"],target_units=rr["budget"],seed=rr["seed"],method=METHODS[method])
    source_frac=counts[:,:,1:].sum()/counts.sum()
    loss=np.array([t["target_training_mse"] for t in trace])
    assert np.isfinite(loss).all()
    cost.append(dict(**base,checkpoint=key,auxiliary_checkpoints="|".join(rr["aux"]),
                     dqn_seconds=meta["seconds"],preparation_seconds_including_aux_if_new=rr["nuisance_seconds_inclusive"],
                     updates=meta["updates"],actual_source_fraction=source_frac,last_block_target_mse=loss[-1],
                     max_block_target_mse=loss.max(),input_fingerprint=rr["engine"]))
    for b,region in enumerate(["Low","High"]):
        for k,source in enumerate(rr["sources"]):
            # Baselines logically allocate zero to absent source dimensions.
            mass=counts[:,b,1+k].sum() if method!="target" else 0
            alloc.append(dict(**base,region=region,source=source,
                      mean_weight=weights[:,b,k].mean() if method!="target" else 0,
                      mean_total_weight=weights[:,b].sum(axis=1).mean(),
                      realized_region_weight=mass/counts[:,b,:].sum(),
                      realized_all_replay_share=mass/counts.sum(),source_draws=mass))
    for component,idx in [("reward",1),("discounted_continuation",2),("combined",3)]:
        n=draw[1:,:,0].sum()
        # Component diagnostics average equally over source/fold/refresh-block, before replay.
        diags=[fold["reward" if idx==1 else "continuation"] for t in trace for src in t["correction"]
               for fold in src] if method in ("corrected","local") and idx!=3 else []
        def avg(field): return np.mean([d[field] for d in diags]) if diags else ""
        vals=[d["fit_variance"] for d in diags]
        assert all(np.isfinite(list(d.values())).all() for d in diags)
        activity.append(dict(**base,component=component,source_draws=int(n),
                 mean_abs_applied_dollars=factor*draw[1:,:,idx].sum()/n if n else 0,
                 mean_signed_applied_dollars=factor*draw[1:,:,4].sum()/n if idx==3 and n else "",
                 active_fold_block_fraction=np.mean([d["tau"]>0 for d in diags]) if diags else "",
                 mean_kappa=avg("kappa"),mean_signal_model_units_squared=avg("signal"),
                 mean_fit_variance_model_units_squared=avg("fit_variance"),
                 max_fit_variance_model_units_squared=max(vals) if vals else "",
                 max_candidate_component_edit_dollars=factor*(.95 if idx==2 else 1)*max(d["extreme"] for d in diags) if diags else "",
                 max_query_variance_model_units_squared=max(d["query_variance"] for d in diags) if diags else ""))
    return counts


