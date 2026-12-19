# Data and reproduction

The saved tables and figures can be checked offline with `python verify_results.py` from the repository root. The verifier uses the standard library. It checks file hashes, paired estimates, simulation intervals, negative transfer and the discounted stage-loss identity. It does not estimate new policy values or recompute the scenario bootstrap.

## Reference environments

Use separate virtual environments for the two numerical stacks. Run these commands from the repository root. Use the first environment for simulation and the second for both applications.

```bash
python3.9 -m venv .venv-sim
.venv-sim/bin/python -m pip install -r requirements.txt
.venv-sim/bin/python experiments/simulation/run.py

python3.12 -m venv .venv-app
.venv-app/bin/python -m pip install -r requirements.txt
.venv-app/bin/python experiments/inventory_management/run.py
.venv-app/bin/python experiments/battery_control/run.py
```

The original CPU runs used Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1 for simulation, and Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1 and pandas 2.2.3 for the applications. Numerical libraries, CPU architecture and BLAS can affect exact reproducibility. The default checks load the training modules and configuration without reading external data, fitting networks or executing the environments.

## Input files

The simulation generates trajectories from the [specified MDP](../experiments/simulation/environment.py). No download is required.

For full application runs, obtain the inputs under the respective providers' terms. The original files, offline buffers and checkpoints are excluded from this repository. [Input checksums](inputs.json) are relative to `data/raw/`. The runner verifies these files before fitting and checks the generated offline buffers against the frozen hashes. Preserve file contents and line endings. If a file differs, compare its release and preprocessing with the archived specification.

### Retail inventory management

Obtain the [M5 Forecasting Accuracy data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and place the three uncompressed files here.

```text
data/raw/m5/
  calendar.csv
  sales_train_evaluation.csv
  sell_prices.csv
```

The [inventory environment](../experiments/inventory_management/environment.py) selects eight FOODS_3 products with training-period price coverage, spanning the positive sales distribution at CA_1. After the lookback, 180 training weeks start on day d_197. The next 28 weeks are reserved for validation and the last 32 for testing. Target samples contain 60 or 120 nested training weeks. Each source supplies 180 weeks. Each selected week contributes eight product paths.

The state includes stock, inventory coverage, the pending order, lagged sales, a 28-day mean, current price and weekday. Let $m$ be the larger of 0.5 and the trailing 28-day mean. The order options are zero, $2m$ and $5m$, rounded up to whole units. Orders arrive the next day. The purchase cost is 75% of the posted unit price, holding cost is 1% and the lost-sale charge is 25%. A positive order also costs USD 0.25. The simulator charges for starting stock and gives no salvage credit. Training divides rewards by ten. Evaluation uses the original dollar scale.

### Battery storage control

Use the [pinned CityLearn source archive](https://github.com/citylearn-project/CityLearn/archive/c097e442283d2f57fb982b5897b2ff46044ddad9.zip). Extract its contents under `data/raw/citylearn/` so the package and data paths are siblings.

```text
data/raw/citylearn/
  citylearn/energy_model.py
  citylearn/base.py
  ...
  data/datasets/citylearn_challenge_2022_phase_all/
    schema.json
    pricing.csv
    Building_1.csv ... Building_17.csv
```

The [battery environment](../experiments/battery_control/environment.py) uses the original battery and photovoltaic models. Days 0–239 are for training, 240–287 for validation and 288–364 for testing. Targets use nested sets of 84 or 168 training days. Sources use 240. Four behavior trajectories share each training day's exogenous inputs. They do not count as four independent dates.

The state contains battery charge, net demand, load, photovoltaic generation, tariff and cyclic time and day features. The three commands request negative nominal power, zero or positive nominal power. The battery determines realized energy. Only positive grid imports incur cost. Each day starts empty with no end-of-day salvage credit.

## Full reproduction

Only the following commands launch training. Each runs all four methods for its own task and writes to a separate, ignored directory under `runs/`. The default is one worker. Use `--workers 2` for two CPU workers.

```bash
.venv-sim/bin/python experiments/simulation/run.py --train
.venv-app/bin/python experiments/inventory_management/run.py --train
.venv-app/bin/python experiments/battery_control/run.py --train
```

The [runner](../src/runner.py) restores the original flat module names in each working directory. It shares the same [network](../src/dqn.py) across tasks and preserves separate finite-state and observed-state estimators. The original simulation protocol, checks and hashes are archival records. Use the commands here in place of historical paths in that protocol. The application protocol lists the final targets. Each target's `frozen.json` specifies the exact pools, cut point, budgets and source scores. The compressed support tables retain the columns needed for the published weak-support diagnostics.

Completed fits are cached. Rerun the same command after an interruption. Use a fresh working directory for a different input release or code revision. Simulation tables appear in `runs/simulation/results/formal/summary/`, and application tables in `runs/inventory_management/results/m5/` and `runs/battery_control/results/city/`. The original figures are preserved separately. Full training does not redraw them.
