# Daily hotel pricing

Compare offline CQL, online Double DQN, and simple pricing rules. Each experiment
starts at DTA 30, 60, or 90 and chooses a price daily through arrival.

## Run the notebooks

Use the `offline-model` branch. Set the same `RUN_NAME`, `DRIVE_FOLDER`, and
configuration in all five notebooks. They clone this repository and save outputs
to Google Drive. Select a GPU runtime for training.

1. **[01_prepare_environment](notebooks/01_prepare_environment.ipynb):** prepare hotel
   scenarios and save their starting states.
2. **[02_collect_offline_data](notebooks/02_collect_offline_data.ipynb):** collect random
   pricing experiences and check the exported data.
3. **[03_train_offline_cql](notebooks/03_train_offline_cql.ipynb):** train CQL and compare
   settings and checkpoints on validation scenarios.
4. **[04_train_online_dqn](notebooks/04_train_online_dqn.ipynb):** train through simulator
   interaction and compare checkpoints on validation scenarios.
5. **[05_evaluate_models](notebooks/05_evaluate_models.ipynb):** freeze model choices,
   evaluate reserved test scenarios, and export tables and figures.
6. **[06_analyze_models](notebooks/06_analyze_models.ipynb):** compare CQL and DQN with
   paired intervals, inspect hotel types, training seeds, and action choices. Run on CPU
   after notebook 05; it reads existing exports and saves results to `analysis_06/`.

For a private repository, add a read-access `GITHUB_TOKEN` to Colab Secrets and
allow notebook access. Publish this branch before running the Colab setup.
The default Drive destination is `MyDrive/DeepPace/<RUN_NAME>/`.

Use validation to select models. Run the final test after development is complete.
Keep the executed notebooks, logs, and checkpoints together. The full experiment was completed in Colab; see [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)
for the reviewed results. Local checks use the separate `smoke.json` configuration.

## Environment

| Item | Definition |
|---|---|
| Scenario | One world seed, hotel, and stay date |
| Episode | One pricing rollout on a scenario |
| Horizon | 31, 61, or 91 daily decisions, including DTA 0 |
| Warm-up | Ordinary pricing from DTA 365 until the day before agent control |
| Actions | 0 = ×1.0, 1 = ×1.2, 2 = ×0.8 of today's ordinary quote |
| Reward | Accepted booking revenue minus refunds at original booking prices |
| Objective | Total net revenue through arrival; discount factor 1 |

The 26 exact observation values are DTA, capacity, booked rooms, ordinary quote,
competitor quote, and seven days each of accepted bookings, cancellations, and
posted multipliers. History runs oldest to newest. Available inventory and occupancy
are derived from capacity and booked rooms. Future demand and pending cancellations
are hidden. Seven-day history does not reveal the simulator's full state.

Both models divide DTA by 90, room counts by 650, quotes by 1,000, and leave
multipliers unchanged. Training divides every reward by 1,000. These are fixed
unit scales without clipping or capacity normalization; exports retain raw currency
rewards. See [SIMULATOR.md](SIMULATOR.md) for daily processing and random draws.

## Data and training

| Split | World seeds | Hotels | Stay dates | Scenarios |
|---|---|---:|---|---:|
| Train | 310001–310004 | 40 | All 2023 dates | 14,600 |
| Validation | 320001–320002 | 20 | All 2024 dates | 7,320 |
| Test | 340001–340002 | 20 | All 2025 dates | 7,300 |

Each world contains two hotels per hotel type. World seed plus property ID identifies
a hotel. Splits hold out both hotel realizations and years. Seven rollouts per training
scenario give **102,200 episodes per horizon**, or 306,600 episodes and 18,702,600
transitions across all three horizons. Each collection action has probability 1/3.
Rollouts vary booking and cancellation draws while retaining the scenario and warm-up.

Both learners use a 26 → 128 → 128 → 3 value network, Adam at 0.0003, batch size 512,
and training seeds 42, 43, and 44. CQL compares penalties 0.01, 0.1, and 1.0 at 25k,
50k, and 100k updates. Online Double DQN receives the same 102,200-episode interaction
budget per horizon and fit, with checkpoints after passes 1, 4, and 7. Its exploration
falls from 1.0 to 0.1; replay holds 500,000 transitions. Exact settings are in
[configs/full.json](configs/full.json).

Selection averages validation revenue across all training seeds. One setting/checkpoint
is chosen per method and horizon; all seeds are retained without an ensemble. Every
choice is frozen before test evaluation. Equal episode budgets do not imply equal
update counts or tuning costs.

## Code and saved files

| File | Function |
|---|---|
| `src/environment.py` | Daily actions, observations, random draws, and accounting |
| `src/data.py` | World preparation, warm-up, collection, and data checks |
| `src/models.py` | Value networks, learning targets, CQL penalty, and replay |
| `src/training.py` | Training, recovery, and validation |
| `src/evaluation.py` | Model selection, matched benchmarks, and metrics |
| `src/reporting.py` | Tables and plots |
| `src/common.py` | Settings, atomic writes, and provenance |
| `src/workflow.py` | Command-line stage runner |
| `simulator/` | Bundled demand and pricing modules |

A run folder contains `worlds/`, `data/`, `models/`, `selection.json`, and
`evaluation/`. Manifests record settings, Python/package versions, and source/data
checksums. Use a new run name after changing settings or source code.

Simulation uses CPU workers; model training uses the GPU. Training arrays are cached
on local runtime disk to avoid random reads from Drive. Completed collection batches
are reused. CQL resumes from its latest saved update; online training resumes from
the last completed pass with its replay buffer. An interrupted partial pass is repeated.
Resume on the same software and device for numerical reproducibility.

## Local checks

From the repository root, use Python 3.12 with the packages in `RL/requirements.txt`:

```bash
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m pytest -c RL/pytest.ini RL/tests -q
python -m RL.src.workflow prepare --config RL/configs/smoke.json --run RL/outputs/smoke
python -m RL.src.workflow collect --config RL/configs/smoke.json --run RL/outputs/smoke
python -m RL.src.workflow cql --config RL/configs/smoke.json --run RL/outputs/smoke --device cpu
python -m RL.src.workflow dqn --config RL/configs/smoke.json --run RL/outputs/smoke --device cpu
python -m RL.src.workflow evaluate --config RL/configs/smoke.json --run RL/outputs/smoke --device cpu
```

The simulator is included; no sibling checkout or external simulator installation is
required. For local notebook checks, set `PRICING_CONFIG=smoke.json` and `PRICING_RUN`
to a run directory. The smoke seeds are separate from the full experiment.
[verification.json](verification.json) records the checks performed.

## Evaluation

Benchmarks are ordinary pricing, always +20%, always −20%, and +20% when occupancy
is at least 40%. Report final revenue, revenue lift, occupancy, seed variation, and
hotel-type results. Compare methods within each horizon. Final revenue includes
warm-up bookings; episode reward measures the change after agent control begins.

Confidence intervals average training seeds within each scenario before resampling
world/hotel/month groups. They describe the reserved simulated worlds, not real-market
performance. Repeated rollouts and training seeds are not independent hotel scenarios.

Method references: [CQL](https://arxiv.org/abs/2006.04779),
[Double DQN](https://arxiv.org/abs/1509.06461).
