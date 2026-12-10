# Simulator

The bundled simulator supplies hotel properties, demand, booking patterns, ordinary
quotes, and competitor quotes. `data.build_world` prepares these values once for
each world. The simulator modules in `simulator/deeppace_sim/` are unchanged;
`snapshot.json` records their checksums.

`environment.BatchEnv` runs daily pricing in this order:

1. Generate requests at the chosen price.
2. Accept bookings up to available inventory.
3. Process cancellations and refund the original booking prices.

Only accepted bookings can cancel. DTA 0 is processed once, then the episode ends.

Warm-up runs ordinary pricing before agent control. Saved starting states include
booked rooms, revenue, pending refunds, and seven days of history. Each policy
receives a fresh copy of the same starting state.

Random draws are keyed by world, hotel, stay date, rollout, day, and booking slot.
Changing a price does not shift another day's random draws. Rollout zero supplies
warm-up and matched evaluation; rollouts one through seven supply training outcomes.
The random layout is `splitmix64-quantile-v1`; individual outcomes need not match
the batch generator's draws.

The agent sees current quotes, inventory, DTA, and seven completed days of bookings,
cancellations, and price multipliers. Hidden demand and pending cancellations stay
inside the simulator.
