# Selective Transfer DQN v8 — final simulation protocol

Freeze date: 2026-12-08 (user's America/New_York calendar). No Git is used.
v7/KD tuning is frozen. This experiment executes only the four requested methods;
it neither tunes coefficients nor starts sensitivity, distillation or v9 studies.

## Fixed methodology

The v6 `_network.py`, `learner.py`, `_correction_v3.py`, `correction.py`,
`environment.py`, `mdp_utils.py`, and `randomization.py` are copied byte for byte.
`weights_v6_reference.py` archives the original weight code. The sole change in
`weights.py` filters the execution dictionary to its original `local` entry, so
other weight-only variants are not computed. Its predictors, objective, solver,
fallback rules, support checks and cross-fitting are otherwise identical.

All final students use all nT target trajectories, 32×32 ReLU, Adam lr=.001,
batch64, 4000 updates, target synchronization every200 and weight refresh every400.
H=10, gamma=.95, bootstrap64, correction_mode=shrunk_stage. KD and both optional
penalties are zero. Main students start from the same initialization within seed.

The target-only loss is mean squared Bellman residual on target replay alone.
Other methods use the unchanged stratified mixture MSE, with target labels
rT+gamma V(next) and source labels rS+delta_r+gamma[V(next)+delta_c^V]. Terminal
continuation and its correction are zero. EB shrinkage and estimators are unchanged.
Direct Pooling sets effective corrections to zero; All-Source Correction uses
the existing corrections with nominal u[k,b]=.125. Both retain the original v6
source eligibility rules and nominal source share .5; realized counts are saved.
No separate unfiltered pooling baseline is introduced.

Original Local minimizes the original held-out prediction error

Rhat_b(u) = mean_{i,h in region b}
 [Y_T,ih^(-i) - B_T^(-i)(h,S,A) - sum_k u[k,b] D_k^(-i)(h,S,A)]²,

subject to u>=0 and sum(u)<=.5. Alpha_b=sum(u) is derived. Region b=I(Z>0).
No intensity, decision-aware or teacher penalty is used. Unsupported predictions
fall back to the target predictor; the existing sparse-region fallback remains.

The notation (-i) excludes the whole outer trajectory fold containing i.
Two independent target-only reference paths fit opposite folds; correction uses
two inner trajectory folds inside the fitting portion. These auxiliary paths,
bootstrap draws and observed-data nuisance fits are reused across Bellman updates.
Neither current student values nor held-out outcomes feed back to reference
networks. The OOF fitting risk is not an independent policy-value estimate.

Replay probabilities are p(b,T)=nu_b(1-alpha_b), p(b,S_k)=nu_b u[k,b], where nu
is the target empirical region frequency. Eligible rows are uniform within each
domain/region. Minibatch losses use unit weights; u is not applied a second time.

## Unchanged environment and new formal grid

Z in {-1,1}, U in {-2,-1,0,1,2}, actions {0,1,2}; uniform initial state and logging
actions; independent N(0,1) reward noise. At every stage,

r(z,u,a)=.3z-.5[a-(1+.5z+.25u)]²-chi(z)a²+xi.

P(Z'=1)=sigmoid(.6z+.2u+beta(z)(a-1)); P(U'=v) proportional to
exp(-.5[v-.6u-.3(a-1)]²), v=-2,...,2, conditionally independent of Z'.
Target/exact: (chi,beta,xi)=(0,.7,0); offset: (0,.7,1); incompatible: (.4,-.3,0).
Continuation ends after the reward at stage10. No environmental recalibration.

composition_0/25/50/100 replace canonical roles sequentially. Even compatible
roles are exact, odd compatible roles have the constant +1 reward offset.
**25% uses canonical role0 exact and roles1,2,3 incompatible**, as already
implemented in v6. Physical source k maps to (k-replicate_index)%4. With 15
replicates, rotations occur 4/4/4/3 times; this is not exact four-way balance.
There are always four source datasets, each1000 trajectories.

New seeds38000..38014, checked disjoint from historical configuration seeds.
Four pools × nT={50,200,500,1000} ×15 seeds =240 cells,960 reported results.
Only60 full target-only networks are fitted and reused across pools, plus720
transfer networks. The unchanged Local procedure additionally fits120 opposite-
fold reference networks (two per seed/budget), reused across source pools.
No exploratory v6/v7 fit is used as a formal baseline.

Target logs use seed100000+replicate; physical source k uses1000000+10*replicate+k.
Initial states, actions, transitions and reward shocks have separate stage RNG
families. Target prefixes are nested exactly; target data are identical across
pools. Source random numbers are paired across compositions and budgets within
seed. Domain and component roots are separated using the original v6 namespace.
All identifiers, expanded RNG states, environment roles and data hashes are
audited. Compatibility labels are never passed to fitting or source selection.

## Execution and verification

Freeze configs/code before any v8 fit. Preflight verifies environment construction,
RNG separation, prefixes, data IDs and fairness. One full-budget composition_25,
nT50, seed38000 cell is the minimal smoke test; its four final models count toward
the formal grid and are reused. No short-fit pilot or additional hyperparameter
experiment is run. Four CPU workers each process whole replicate chunks, avoiding
duplicate target/reference fits and write races within a replicate.

Data, references, gates, completed student checkpoints and evaluations use exact
code/config/data hashes. Outputs are atomically saved after each component/model/
cell, and per-seed status updates continuously. Resume reuses valid components;
an interrupted incomplete fit restarts from its paired seed. Failures are recorded
and never automatically retried due to poor return. Methods/seeds stay frozen.

## Four evaluation groups and uncertainty

1. Exact greedy target return, with paired Local−Target-only, Local−Pooling,
Local−Correction, and Correction−Pooling. Oracle DP is post-training only.
2. Negative transfer delta<−1e−12 relative to same-seed Target-only; frequency and
mean downside=max(−delta,0) including zeros. The threshold only handles numerical
ties. Frequency uses Wilson95% intervals; MCSE is SD(indicator)/sqrt(15).
Downside and paired contrasts use pointwise Student-t14 intervals.
3. Own-policy target-visitation expected decision loss E[V*_h(S)-Q*_h(S,A)].
Discounted paired stage-loss sums must equal minus paired return differences.
Stage means are not independent observations or same-state causal decompositions.
4. Local borrowing alpha, allocation by physical/canonical source, compatible/
incompatible status, region and budget. Summarize blocks within seed before
MCSE; actual replay fractions and support effects are recorded for all methods.

Continuous means: MCSE=sample SD/sqrt(15), pointwise95% t14 intervals. Cross-pool
or cross-budget summaries, if any, first average within seed. No multiplicity
adjustment, equivalence claims, guarantees against negative transfer, or use of
stage/configuration counts to inflate replication. No softened-policy or unrelated
correction diagnostics are added to this four-group final comparison.

Four core figures: absolute target returns; paired Local improvements; negative
transfer frequency/downside; borrowing allocation with a compact stage-loss panel.
The report separates correction gains from incremental selection gains and states
where Pooling, Correction or Target-only remain competitive.

## Reproduction (from project root)

```sh
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/configure.py
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/check.py --phase preflight
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/run.py --phase smoke
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/check.py --phase smoke
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/run.py --phase formal --workers 4
PYTHONPYCACHEPREFIX=/tmp/v8_pycache MPLCONFIGDIR=/tmp/v7_mpl .venv-1/bin/python dqn/new_design_v8/summarize.py
PYTHONPYCACHEPREFIX=/tmp/v8_pycache .venv-1/bin/python dqn/new_design_v8/verify.py
```

All v4–v7 files are inventoried before execution. Volatile .DS_Store metadata is
tracked separately; experiment code/configs/models/results must remain unchanged.
No Git, distillation, sensitivity or real-data experiment is used. Stop after v8.
