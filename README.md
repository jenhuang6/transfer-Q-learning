# Selective Transfer for Offline Q-Learning

Jennifer Huang · Department of Statistics, George Mason University

[Presentation](report/presentation.pdf) · [Code](src/) · [Detailed results](results/README.md) · [Reproducibility](data/README.md)

**When does borrowing data from other environments improve a policy?** A store with limited sales history might use records from other stores to plan its orders. A store with similar demand during shortages, however, may be a poor guide when inventory is high.

We ask whether choosing sources separately for different states improves decisions after we correct for differences in rewards and transitions.

## Methodology

In offline Q-learning, training uses a fixed set of recorded transitions. A deep Q-network (DQN) estimates the discounted return from taking each available action. At decision time, the policy chooses the action with the highest estimated return.

### Step 1 · Bellman target correction

The Bellman target combines the immediate reward with the estimated value of the next state. Both quantities can differ across environments, even for the same state and action. For a transition from source $k$, we use the corrected target

```math
\widetilde{Y}_k =
\underbrace{R + \widehat{\delta}_{r,k}}_{\text{corrected reward}}
+ \gamma(1-D)
\underbrace{\left[V(S') + \widehat{\delta}_{c,k}^{V}\right]}_{\text{corrected continuation}}.
```

The two corrections estimate target-minus-source differences in expected reward and continuation value, using the same frozen value function $V$ in both environments. Empirical Bayes shrinkage pulls uncertain estimates toward zero. At termination, $D=1$ and only the corrected reward remains.

### Step 2 · Local source selection

We divide states into regions, such as low and high inventory coverage. Within each region, we choose source weights that minimize Bellman prediction error on held-out target observations. Cross-fitting keeps complete trajectories together in simulation and calendar blocks together in the applications.

These weights determine how often the DQN samples each source. At least half of replay in each region comes from the target.

| Method | How it uses source data |
|---|---|
| Target-only DQN | Trains exclusively on target observations |
| Direct Pooling | Samples sources equally without correction |
| All-Source Correction | Corrects Bellman targets and keeps equal source weights |
| Original Local Selection | Corrects Bellman targets and learns region-specific weights |

All four methods use the same target observations, initial network parameters and final training budget within each paired comparison. We use two hidden layers of 32 units and discount future rewards by 0.95 per decision.

## Simulation Study

*Source Compatibility and Target Sample Size*

We varied the share of compatible sources and the amount of target data while holding the total source sample fixed. Compatible sources matched the target or added a constant reward offset. Incompatible sources changed both action costs and transition probabilities.

| Simulation design | Specification |
|---|---|
| One episode | 10 decisions, 10 possible states, 3 actions sampled uniformly during data collection |
| Local regions | States grouped by $Z=-1$ or $Z=+1$ |
| Source sample | 4 sources × 1,000 trajectories, with 0%, 25%, 50% or 100% compatible |
| Target sample | 50, 200, 500 or 1,000 nested trajectories, shared across source pools |
| Replication | 15 independent paired seeds per setting, 4,000 updates per final network |
| Evaluation | Exact greedy policy return by dynamic programming under the [known target model](experiments/simulation/environment.py) |

[![Greedy target returns by training sample size and source compatibility](figures/simulation/target_policy_return.png)](figures/simulation/target_policy_return.pdf)

*Higher returns are better. Shaded bands show pointwise 95% confidence intervals across 15 paired simulation seeds.*

**Local selection helped most with limited target data and a mixed source pool.** With one compatible source and 50 target trajectories, Local improved return over Correction by **0.329** (paired 95% interval 0.242 to 0.417). At 1,000 trajectories, the gain fell to 0.014 and its interval included zero. When every source was compatible, Direct Pooling remained competitive.

With 50 trajectories and one compatible source, Local [allocated most of its source replay](figures/simulation/compatible_source_replay_allocation.pdf) to that source while still borrowing close to the cap.

[Paired effects of correction and selection](figures/simulation/correction_and_local_selection_benefits.pdf) · [Negative transfer](figures/simulation/negative_transfer_risk.pdf)

## Real Data Analysis

Historical records provided demand, load and price inputs. We generated training actions in each simulator, then evaluated all methods on the same held-out dates. The results measure simulated returns and cannot establish changes in actual profits or electricity bills.

### Data and study design

| Design | Retail inventory management | Battery storage control |
|---|---|---|
| Data | M5 daily sales, prices and calendar | CityLearn 2022 hourly load, solar generation and tariffs |
| Target domains | Stores CA_4, TX_1 and WI_1 | Buildings 2, 6 and 12 |
| Training window | 2011-08-13 to 2015-01-23 · 180 weeks | Days 0–239 · 240 days |
| Reserved for validation | 2015-01-24 to 2015-08-07 · 28 weeks | Days 240–287 · 48 days |
| Test window | 2015-08-08 to 2016-03-18 · 32 weeks | Days 288–364 · 77 days |
| Target sample | 60 or 120 weeks × 8 products | 84 or 168 days × 4 behavior trajectories |
| Per source | 180 weeks × 8 products | 240 days × 4 behavior trajectories |
| Decision horizon | 7 daily ordering decisions | 24 hourly battery commands |
| Local regions | Low or high inventory coverage | Low or high net demand |
| Held-out scenarios per target | 32 weeks × 8 products = 256 product-weeks | 77 building-days |
| Test outcome | Discounted profit per product-week | Negative discounted grid import cost per building-day |

CityLearn day indices start at zero. We sampled weeks or days in a fixed random order within the training window, so the smaller sample sits inside the larger one. Repeated trajectories on the same day share the same external conditions.

We ranked candidate sources using training observations of states, rewards and state changes. The **Similar** pool used four relatively close sources. The **Mixed** pool combined two close and two more distant sources. We used three paired initializations and 30,000 updates per final network.

<details>
<summary>Source stores and buildings for each target</summary>

| Target | Similar pool | Mixed pool |
|---|---|---|
| Store CA_4 | TX_3, TX_2, WI_3, WI_2 | TX_3, TX_2, CA_1, CA_3 |
| Store TX_1 | TX_2, TX_3, WI_2, CA_2 | TX_2, TX_3, WI_3, CA_3 |
| Store WI_1 | TX_2, WI_3, TX_3, WI_2 | TX_2, WI_3, CA_1, CA_3 |
| Building 2 | 14, 8, 9, 3 | 14, 8, 10, 17 |
| Building 6 | 13, 14, 11, 10 | 13, 14, 17, 4 |
| Building 12 | 15, 7, 4, 5 | 15, 7, 14, 8 |

</details>

### Retail Inventory Management

*Cross-Store Transfer*

We selected eight shared grocery products from the FOODS_3 department using training-period price coverage and sales volume. In the [inventory simulator](experiments/inventory_management/environment.py), historical sales approximate demand. The policy observes stock, pending orders, recent sales, price and weekday. It places no order, a small order or a large order for next-day delivery. Profit accounts for purchasing, holding, shortages and fixed ordering costs.

Local outperformed Target-only in 9 of the 12 combinations of store, source pool and training budget. Its [advantage over Correction](figures/real_data/m5_transfer_effects.pdf) varied by store. Only TX_1 gained on average across both pools and budgets.

### Battery Storage Control

*Cross-Building Transfer*

The [battery simulator](experiments/battery_control/environment.py) starts each day with an empty battery. Given its charge, building load, solar generation, tariff and time, the policy chooses to discharge, hold or charge. The simulator bills positive grid imports and gives no credit for exports.

Local and Correction produced numerically matching returns on every test day in **34 of 36 paired fits**. Matching returns alone cannot establish that the policies took identical actions.

## Conclusion

Local selection improved returns most clearly in mixed-source simulations. Its weights minimize one-step prediction error, which need not improve cumulative return. With only three targets per application, the evidence for a consistent advantage over correction alone remains limited.

## Reproducibility

Verify the archived results with Python alone, without downloading data or training models.

```bash
python verify_results.py
```

The [reproduction guide](data/README.md) covers installation, data access and training commands. The [results guide](results/README.md) links to per-seed estimates, paired comparisons and uncertainty calculations.
