# Daily hotel pricing: experiment design and results

We compared **offline CQL, online Double DQN, and simple pricing rules using the same environment, observations, and three price choices**. We repeated the comparison for agents starting 30, 60, and 90 days before arrival.

**Main result:** CQL improved revenue over ordinary pricing at all three horizons and scored higher than DQN. However, both learners earned less than always charging 20% above the ordinary quote and the occupancy rule. This experiment demonstrates improvement over ordinary pricing, but not an advantage over the stronger simple rules.

## 1. What the agent learns

Each episode prices **one hotel for one stay date**. Every day, the agent observes current conditions, chooses a price, and receives the resulting net revenue change. Its objective is to maximize total net revenue through arrival.

The anchor is today's ordinary quote. It provides a reference price, not a label identifying the best action. For an anchor of 200, the agent can post 200, 240, or 160. It learns which choice has the highest expected future return given inventory, time remaining, current quotes, and recent booking history.

There is no supplied “correct price” for each observation. We assess a policy by the revenue it earns in matched simulator scenarios. Ordinary pricing and the other rules are benchmarks, not ground-truth optimal policies.

## 2. Episode and warm-up

DTA means days to arrival. These are three separate experiments with daily decisions, not three decision dates within one episode.

| Starting DTA | Agent controls | Decisions per episode | Ordinary-price warm-up |
|---|---|---:|---|
| 30 | DTA 30 through 0 | 31 | DTA 365 through 31 |
| 60 | DTA 60 through 0 | 61 | DTA 365 through 61 |
| 90 | DTA 90 through 0 | 91 | DTA 365 through 91 |

Warm-up lets the hotel begin with earlier bookings, booked revenue, and recent history. It is calculated and saved before training. Warm-up transitions are excluded from the agent's training data. Within each horizon, all policies start from copies of the same saved conditions.

## 3. Shared environment

| Item | Design |
|---|---|
| Actions | `0 → ×1.0`, `1 → ×1.2`, `2 → ×0.8` of today's anchor |
| Current observation | Exact DTA, capacity, booked rooms, anchor price, and competitor price |
| Recent history | Accepted bookings, cancellations, and posted multipliers for the previous seven completed days |
| Input size | 26 values: 5 current values and 21 history values |
| Reward | Accepted booking revenue minus refunds at original booking prices |
| Objective | Maximize cumulative reward; discount factor 1 |
| Daily order | Generate requests → accept bookings up to inventory → process cancellations |
| Episode end | After processing DTA 0 once |
| Hidden information | Future demand, future quotes, and pending cancellation schedules |

The 26 inputs are arranged as follows. Each history entry is a separate daily value, not a seven-day total.

| Information | Number of values |
|---|---:|
| Current DTA, capacity, booked rooms, anchor price, competitor price | 5 |
| Accepted bookings on each of the previous seven days | 7 |
| Cancellations on each of the previous seven days | 7 |
| Posted multiplier on each of the previous seven days | 7 |
| **Total** | **26** |

The seven-day window is a design choice, not a simulator requirement or a proven optimal window. Including past prices helps distinguish low bookings after a price increase from low bookings caused by weaker demand. The observation does not expose the simulator's full internal state.

Both models are neural networks. They receive numerical values rather than categories such as “low occupancy.” Scaling changes units without grouping distinct values together. For network training, DTA is divided by 90, room counts by 650, and quotes by 1,000; multipliers are unchanged. Rewards are divided by 1,000 during training. Reported revenue remains in the original currency units.

## 4. Data and episode budgets

A scenario is a world seed, hotel, and stay date. An episode is one rollout on that scenario. Different rollout seeds vary booking and cancellation outcomes.

| Split | Stay dates, inclusive | Days | World seeds | Hotels | Scenarios per horizon |
|---|---|---:|---|---:|---:|
| Training | 2023-01-01–2023-12-31 | 365 | 310001–310004 | 40 | 14,600 |
| Validation | 2024-01-01–2024-12-31 | 366 | 320001–320002 | 20 | 7,320 |
| Test | 2025-01-01–2025-12-31 | 365 | 340001–340002 | 20 | 7,300 |

We used every stay date in these years; 2024 is a leap year. These are stay dates, not episode lengths: each scenario still has 31, 61, or 91 agent decisions before and on its stay date. Each world has ten hotels: two each of airport, convention, resort, suburban select, and urban business. Splits reserve different hotel realizations as well as different years; they do not hold out entire hotel types.

For offline collection, each action is sampled independently with probability one-third each day. Seven rollouts per training scenario give **102,200 episodes per horizon**.

| Starting DTA | Offline episodes | Recorded transitions |
|---|---:|---:|
| 30 | 102,200 | 3,168,200 |
| 60 | 102,200 | 6,234,200 |
| 90 | 102,200 | 9,300,200 |
| **Total** | **306,600** | **18,702,600** |

CQL reuses this fixed dataset across its fits. DQN receives 102,200 interaction episodes per horizon and training seed. The learners share scenario and rollout keys, but their prices and resulting experiences differ. Equal episode budgets do not mean equal gradient-update counts or tuning costs.

## 5. Learners and model selection

| Item | Offline CQL | Online Double DQN |
|---|---|---|
| Experiences | Previously collected, fixed dataset | Collected while interacting and learning |
| Training objective | Value-prediction loss + conservative penalty | Value-prediction loss |
| Value target | Double DQN target | Double DQN target |
| Settings compared | CQL penalties 0.01, 0.1, and 1.0 | One configured setting |
| Checkpoints compared | 25,000, 50,000, and 100,000 updates | Passes 1, 4, and 7 through training scenarios |
| Exploration | Random collection completed before fitting | Random-action probability falls from 1.0 to 0.1 |

“Offline” describes where experiences come from; “Double DQN target” describes how the learning target is calculated. Both use today’s reward plus an estimated next-decision value, with no future value at episode end. The current network chooses the next action, and a separate target network estimates its value. CQL adds its conservative penalty to the prediction loss; using this target does not make it online.

Both use a `26 → 128 → 128 → 3` network, Adam with learning rate 0.0003, batch size 512, discount 1, and training seeds 42, 43, and 44. DQN's replay memory holds 500,000 transitions. CQL's penalty discourages high values for actions poorly supported by the recorded data.

For each method and horizon, we selected the setting and checkpoint with the highest validation revenue averaged across all three training seeds. All seeds were retained; we did not choose the best seed or combine the networks into an ensemble. Choices were saved before test evaluation.

| Starting DTA | Selected CQL penalty / updates | CQL validation revenue | Selected DQN pass | DQN validation revenue |
|---|---|---:|---:|---:|
| 30 | 1.0 / 50,000 | 47,955.30 | 7 | 47,659.30 |
| 60 | 1.0 / 100,000 | 48,159.46 | 4 | 47,621.39 |
| 90 | 0.1 / 100,000 | 48,321.83 | 7 | 48,030.04 |

During validation and testing, parameters stay fixed and random exploration is disabled. Prices can still change each day as observations change. That is dynamic decision-making, not further training.

## 6. Five-stage workflow

| Notebook | Function | Inputs and saved outputs |
|---|---|---|
| [01_prepare_environment](notebooks/01_prepare_environment.ipynb) | Prepare and verify scenarios | Configuration → worlds, scenario lists, warm-up states, and checks |
| [02_collect_offline_data](notebooks/02_collect_offline_data.ipynb) | Collect random pricing experiences | Training scenarios → verified transition batches and collection summaries |
| [03_train_offline_cql](notebooks/03_train_offline_cql.ipynb) | Fit CQL and measure validation revenue | Recorded transitions → checkpoints, losses, and validation scores |
| [04_train_online_dqn](notebooks/04_train_online_dqn.ipynb) | Learn through simulator interaction | Training worlds → checkpoints, replay state, losses, and validation scores |
| [05_evaluate_models](notebooks/05_evaluate_models.ipynb) | Freeze choices and compare policies | Validation scores and reserved test worlds → selections, revenue tables, occupancy, intervals, and price paths |

Simulation uses CPUs; neural-network training uses the GPU. Implementation is under `RL/src/`, with the bundled simulator under `RL/simulator/`. The completed run used `full.json` and saved artifacts to `MyDrive/DeepPace/pricing-v1/`.

## 7. Test comparison

Every policy was evaluated on the same **7,300 scenarios per horizon**, with matched starting inventory and underlying random draws. The benchmarks were:

- **Ordinary:** post the anchor each day.
- **Always high:** post 1.2 × anchor each day.
- **Always low:** post 0.8 × anchor each day.
- **Occupancy rule:** post 1.2 × anchor when occupancy is at least 40%; otherwise post the anchor.

The main outcome is final net revenue, including revenue booked during warm-up. Episode reward measures the change after agent control begins. For each horizon, revenue lift is the percentage difference in total revenue relative to matched ordinary pricing, after averaging learned-policy training seeds within each scenario.

| Policy | DTA 30 lift | DTA 60 lift | DTA 90 lift |
|---|---:|---:|---:|
| Ordinary | 0.000% | 0.000% | 0.000% |
| Offline CQL | +0.460% | +0.989% | +1.402% |
| Online DQN | −0.147% | −0.203% | +0.802% |
| Always high | +0.661% | +1.458% | +2.140% |
| Always low | −1.857% | −3.411% | −4.688% |
| Occupancy rule | **+0.852%** | **+1.701%** | **+2.370%** |

Ordinary pricing earned mean final revenue of **56,941.97** at every horizon. At DTA 90, CQL earned **57,740.32**, DQN earned **57,398.37**, and the occupancy rule earned **58,291.69** per scenario on average.

The reported 95% intervals for revenue lift were:

| Starting DTA | CQL | DQN |
|---|---|---|
| 30 | +0.379% to +0.536% | −0.288% to −0.018% |
| 60 | +0.862% to +1.106% | −0.403% to −0.008% |
| 90 | +1.227% to +1.566% | +0.668% to +0.934% |

These intervals use 1,000 bootstrap samples of world/hotel/month groups after averaging training seeds within each scenario. They measure variation within the reserved simulated worlds, not uncertainty about performance in real hotels. They compare each method with ordinary pricing, not directly with another learner.

## 8. What the results mean

**CQL improved on ordinary pricing consistently.** All three training seeds had positive aggregate lift at every horizon. Hotel-type results were also positive except suburban select at DTA 30, where lift was −0.04%. At DTA 90, CQL improved revenue across all five hotel types, from +0.81% to +1.55%.

**DQN benefited from the longer horizon.** Its average lift was slightly negative at DTA 30 and 60. At DTA 90, all three training seeds and all five hotel types had positive lift. More training was not always better: validation selected pass 4 rather than pass 7 for DTA 60.

**The simple rules remain stronger aggregate benchmarks.** At every horizon, the mean-revenue ranking was occupancy rule, always high, CQL, then DQN. The results do not yet show that a learned policy adds value beyond a simple pricing rule.

**Filling more rooms did not maximize revenue.** At DTA 90, always-low pricing reached 64.2% mean occupancy but lost 4.688% revenue. The occupancy rule reached 56.9% occupancy and gained 2.370%. Ordinary pricing reached 59.4% occupancy.

**Aggregate improvement does not mean winning on every date.** At DTA 90, CQL beat ordinary pricing in 3,392 of 7,300 scenarios. Larger gains on some scenarios can outweigh losses on others.

**A changing posted price does not by itself prove adaptive action selection.** The anchor changes over time, so a constant multiplier also produces a changing price path. In the displayed first DTA 30 test example, CQL followed the +20% action throughout while DQN switched actions. That single example does not establish behavior across the whole test set.

## 9. Follow-up findings from notebook 06

**CQL earned significantly more than DQN at all three horizons under the paired bootstrap analysis.** The adjusted intervals account for the three comparisons and remain above zero.

| Starting DTA | CQL improvement relative to DQN | Adjusted confidence interval |
|---|---:|---|
| 30 | +0.608% | +0.479% to +0.744% |
| 60 | +1.195% | +0.961% to +1.426% |
| 90 | +0.596% | +0.485% to +0.707% |

CQL improved on ordinary pricing in 14 of 15 hotel-type/horizon groups. DQN performed better than CQL for airport and suburban select hotels at DTA 30 and 60, but lost revenue against ordinary pricing for convention and resort hotels at those horizons. **Both learners remained below the occupancy rule in every group.** These subgroup comparisons are descriptive, not separate significance tests.

Action choices varied substantially across training seeds. At DTA 30, CQL's high-price action share ranged from 23.34% to 92.28%. DQN changed actions within a larger share of episodes at DTA 90, but this did not produce higher average revenue. More price changes are not necessarily better decisions.

The findings support CQL over DQN for this completed run, not across all possible training runs or real hotels. The intervals condition on the fitted models and two reserved simulated worlds; dependence between hotel-month groups may remain. The next challenge is to beat the occupancy rule, using controlled training and validation experiments before a fresh held-out evaluation.

## 10. Evidence and next step

[Notebook 06](notebooks/06_analyze_models.ipynb) provides the follow-up analysis: paired CQL–DQN bootstrap intervals, hotel-type results, training-seed variation, action frequencies, and diagnostic cases. It reads the frozen evaluation exports on CPU and writes to `analysis_06/`. All seven code cells completed without recorded errors. The saved outputs confirmed matching scenarios, seeds, dates, and opening conditions; the findings are summarized above.

This report uses the full configuration and implementation, plus saved outputs from the user-executed Colab notebooks. Notebook 02 reported the expected collection totals; notebooks 03–06 contained completed result tables without recorded execution errors. The checkpoint choices in notebook 05 matched the earlier validation results. The underlying Drive checkpoints and episode files were not independently re-audited for this report.

Keep this run as the completed comparison. The follow-up analysis describes action choices, training-seed variation, and hotel-type differences, but does not isolate why the simple rules outperform the learners. The next step is controlled comparisons on training and validation data. Any subsequent model tuning should use training and validation data; a new performance claim after tuning requires a fresh held-out evaluation plan.

The run folder contains `selection.json`, `models/`, and `evaluation/`, including `summary.csv`, `by_seed.csv`, and `episodes.csv`. Preserve these artifacts with the executed notebooks. Exact settings are in [configs/full.json](configs/full.json); daily accounting is described in [SIMULATOR.md](SIMULATOR.md).
