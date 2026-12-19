# Reading the results

| Question | Simulation | Retail inventory | Battery control |
|---|---|---|---|
| What did each fit achieve? | [Per seed](simulation/per_seed.csv) | [Per run](inventory_management/per_run_returns.csv) | [Per run](battery_control/per_run_returns.csv) |
| How did methods compare? | [Paired differences](simulation/paired_summary.csv) | [Paired differences](inventory_management/paired_improvements.csv) | [Paired differences](battery_control/paired_improvements.csv) |
| How often did transfer hurt? | [Summary](simulation/summary.csv) | [Downside](inventory_management/negative_transfer.csv) | [Downside](battery_control/negative_transfer.csv) |
| Which sources supplied replay? | [By source](simulation/source_allocation_summary.csv) | [By source](inventory_management/source_allocations.csv) | [By source](battery_control/source_allocations.csv) |

Simulation method keys are `target` (Target-only DQN), `raw` (Direct Pooling), `corrected` (All-Source Correction) and `local` (Original Local Selection). Application labels are written out. The keys `m5` and `city` identify the inventory and battery tasks.

- **Simulation.** A cell fixes source composition and target budget. Each has 15 paired replications. Return differences subtract the reference within seed. Continuous estimates use pointwise Student t intervals with 14 degrees of freedom. Negative-transfer frequencies use Wilson intervals. Mean downside averages the positive part of the shortfall over all replications, including zeros.
- **Applications.** A cell fixes target, pool and budget. Each has three paired initializations. The columns `seed_mcse` and `scenario_lo95` / `scenario_hi95` quantify different sources of variation. The latter use 2,000 paired bootstrap draws, resampling products and four-week blocks for inventory, or seven-day blocks for battery control. The fitted models remain fixed.
- **Across targets.** [Target averages](target_balanced_effects.csv) weight the four pool-budget settings equally within each target. [Cross-target summaries](cross_target_summary.csv) weight the three targets equally within a setting. Their working independence intervals are descriptive. These targets share time periods and may share source domains.
- **Replay.** The simulation's `compatible_share` is an absolute probability in total replay. `mean_relative_allocation` describes the allocation within source replay. The application tables distinguish regional weights from realized shares of all draws.
- **Provenance.** Model, evaluation and cache filenames in CSVs identify archived artifacts by hash. Large model files and raw trajectories are excluded. Target-only fits reused across pools appear once per comparison. Consult `unique_fit_cost.csv` for computation without double counting.

## Simulation Study

*Source Compatibility and Target Sample Size*

The ten-stage process has ten states $(Z,U)$ with $Z$ equal to −1 or +1 and $U$ ranging from −2 through 2. There are three actions. Four sources contribute 1,000 trajectories each. A compatible source matches the target or adds a constant to every reward. Incompatible sources change both the action cost and the transition probabilities. Source identities rotate across replications.

Each of 15 independent seeds pairs all four methods on the same target observations and initialization. We evaluate greedy policies exactly under the target transition law with discount factor 0.95. Higher returns are better.

[![Greedy target returns for four methods at four levels of source compatibility](../figures/simulation/target_policy_return.png)](../figures/simulation/target_policy_return.pdf)

*Figure 3. Target returns across sample sizes. Shading shows pointwise 95% intervals across simulation seeds.*

Direct Pooling remained competitive when all sources were compatible. With no compatible sources and 1,000 target trajectories, it underperformed Target-only in all 15 replications. Local still underperformed Target-only in 5 of 15.

[![Paired effects of correction over pooling and local selection over correction](../figures/simulation/correction_and_local_selection_benefits.png)](../figures/simulation/correction_and_local_selection_benefits.pdf)

*Figure 4. Each row isolates one step. Shading shows pointwise 95% paired t intervals. Positive values favor the added step.*

- **Correction.** With no compatible sources and 1,000 target trajectories, Correction improved return over Pooling by **0.919** (95% interval 0.848 to 0.991).
- **Selection.** With one compatible source and 50 target trajectories, Local improved return over Correction by **0.329** (0.242 to 0.417). At 1,000 trajectories the difference was **0.014** (−0.005 to 0.033).
- **Allocation.** In the one-compatible-source setting with 50 trajectories, Local assigned that source 41.3% of total replay, compared with 12.5% under uniform borrowing. Total source weight averaged 49.9%, close to the 50% cap.

[Paired estimates](simulation/paired_summary.csv) · [Negative transfer](../figures/simulation/negative_transfer_risk.pdf) · [Source allocation](../figures/simulation/compatible_source_replay_allocation.pdf)

## Real Data Analysis

Historical observations drive two simulators. Each target has a **Similar** pool of four relatively close sources and a **Mixed** pool combining two close and two more distant sources. Source selection uses training information only. Methods share three initialization seeds and the same held-out scenarios.

### Retail Inventory Management

*Cross-Store Transfer*

For eight grocery products in the M5 dataset, historical sales approximate demand. The policy chooses between no order, a small order and a large order. Orders arrive the next day. Profit accounts for purchases, holding costs, shortages and a fixed ordering cost.

The table reports mean discounted simulated profit in USD per product-week over 32 held-out weeks. Each store receives equal weight.

| Source pool | Target weeks | Target-only | Pooling | Correction | Local |
|---|---:|---:|---:|---:|---:|
| Mixed | 60 | −1.867 | −1.675 | −1.661 | **−1.643** |
| Mixed | 120 | **−1.586** | −1.720 | −1.706 | −1.873 |
| Similar | 60 | −1.867 | **−1.145** | −1.175 | −1.178 |
| Similar | 120 | −1.586 | −1.175 | −1.172 | **−1.037** |

[![Store-level paired differences for Local against Target-only and Correction](../figures/real_data/m5_transfer_effects.png)](../figures/real_data/m5_transfer_effects.pdf)

*Figure 7. Each value averages three paired seed differences for one store, source pool and budget. Blue indicates a gain for Local.*

Local exceeded Target-only in **9 of 12** settings and Correction in **6 of 12**. Averaged over the four settings per store, the Local advantage over Correction was positive only for TX_1. For the Mixed pool, Local went from the highest mean return at 60 weeks to the lowest at 120 weeks.

### Battery Storage Control

*Cross-Building Transfer*

CityLearn 2022 supplies hourly building loads, solar generation, tariffs and battery dynamics. Each day starts with an empty battery. The policy discharges, holds or charges over 24 hours. Return is negative discounted grid import cost, evaluated over 77 held-out days.

| Building | Local − Target-only | Local − Correction | Matching Local and Correction returns |
|---|---:|---:|---:|
| 2 | 0.000000 | −0.000643 | 11/12 |
| 6 | +0.000531 | −0.000157 | 11/12 |
| 12 | 0.000000 | 0.000000 | 12/12 |

Differences are in USD per building-day, averaged equally across both pools and budgets of 84 and 168 days. Eleven of the twelve settings had localized support warnings and were retained as conditional pilots. A match requires returns to agree within $10^{-10}$ on every held-out day. All 36 Local fits applied nonzero corrections. Matching returns alone cannot establish that the policies chose identical actions.

## Conclusion

Local changed which sources supplied replay and improved returns in several mixed-source simulations. Its objective measures one-step prediction error, which need not translate into higher policy return. The store and building comparisons give limited evidence for a general advantage over Correction.

Each application has only three targets. Seed variation measures training variability. Scenario intervals resample held-out time blocks and, for inventory, products, conditional on the fitted networks. Neither establishes generalization to new domains. The results describe simulated decisions and cannot establish causal effects on actual profits or electricity bills.
