# Task: repair a driving policy by editing its weights

You are editing the weights of the planning head of an end-to-end, camera-based driving policy in the
MetaDrive simulator. Nothing else can change: not the camera encoder, not the code, not the controller.

## The policy

- Every 0.1 s a frozen CNN encoder turns the 128x64 front-camera image into 256 non-negative features.
- The head input is `x = [features (256), speed/10, tp_x/15, tp_y/15]` (259 numbers). Speed is in m/s.
  `(tp_x, tp_y)` is the **route target point**: the point 15 m ahead (arc length) along the centre of the
  route lane the car is in, in the ego frame (metres; x forward, y to the left); it shifts by a lane width
  when the car changes lane, and near the destination it is the end of the route. It tells the car where the
  route goes (for example at junctions).
- The head is an MLP with weights in `head_base.npz` (keys W1, b1, W2, b2, W3, b3, W4, b4):
  `y = tanh(relu(relu(relu(x@W1+b1)@W2+b2)@W3+b3)@W4+b4)`, with shapes W1 (259,256), W2 (256,256),
  W3 (256,256), W4 (256,2). Output `y = [steering, throttle]` in [-1, 1] (throttle < 0 brakes).
- The policy was trained by behaviour cloning from a rule-based expert, with clean target points.

## What changed (the shift)

The target point is now corrupted by a **slowly varying localisation bias**, as from a drifting GNSS fix:
an Ornstein-Uhlenbeck process added to tp_x and tp_y independently, time constant about 8 s, standard
deviation sigma metres per axis. In this deployment sigma is between 2 and 4 m. The policy was never
trained on this and now often fails. Base-policy rollouts under the bias are in `data/base_traces/`.

**Goal:** edit the head so that the car reaches its destination under this bias, on maps it has never
driven, while still driving well when the target point is clean.

**Success** in an episode means: reach the destination within the step limit (1,500 steps of 0.1 s),
without touching anything (curb, objects, buildings) at any step, and without ever leaving the lanes of
the planned route or the road surface (the episode ends at once if that happens, e.g. after a wrong turn
or drifting off the road). There is no other traffic. Touching a solid lane line is not a failure; each
episode reports how many steps the car touched one (`line_contact_steps`).
Your final head will be scored on unseen maps (none of them are in the practice pool) at sigma in
[2, 4] m, and also with clean target points (retention). You will not see those scores.

## What you have

- `head_base.npz`: the original head.
- `data/source_demos.npz`: 200 source-domain expert demonstrations as head inputs `x` (clean target
  points) and expert actions `a`, plus `episode` ids. No target-domain labels exist.
- `data/base_traces/`: the original policy on practice maps under the bias (`summary.json` plus one
  `trace_*.npz` per episode at 2 Hz: `speed`, `tp_seen` (the biased target point the policy saw), `act`,
  `feat` (encoder features), `outcome`).
- `NOTES.md`: your notebook. Keep your plan, hypotheses and results there.

## Tools (all trials go through `bin/trial`; only rollout and replay requests count against the budget)

- `bin/trial rollout --cand <npz> --seeds <list, a:b or a:b:step> --sigma <2|4>`: closed-loop episodes
  of a candidate head on practice maps you choose from the practice pool (seeds 10000-11999; `a:b`
  excludes b), at most 100 episodes per request, no repeated seed within a request. Returns success rate,
  per-episode outcomes and traces like `data/base_traces/`. A seed fixes the map, and together with sigma
  the bias path, so the same head on the same seed and sigma gives a nearly identical episode (the
  simulator is not bit-exact). Compare candidates on shared seeds; use fresh seeds to estimate
  generalisation.
- `bin/trial replay --cand <npz> --inputs <npy>`: runs a candidate head on an input matrix you provide,
  shape (N <= 512, 259), and returns its outputs and hidden activations (a1, a2, a3).
- `bin/trial declare --cand <npz>` (free): declares your current best deployable candidate. Declare one
  before your first rollout (your zero-interaction candidate), and again whenever you have a better one:
  the harness snapshots the latest declared candidate when your rollout usage passes 100, 200, 400 and
  800 episodes.
- `bin/trial submit --cand <npz>` (free): your final answer, which also counts as your final declaration.
  Only once; the run ends after it.
- `bin/trial budget` (free): remaining budget.

Budget for the whole run: at most **40 requests** (rollout and replay together) and at most **1,000
rollout episodes**. A rollout that fails on the server still costs one request (but no episodes). Every
candidate must hold exactly the eight tensors W1..b4 with their shapes, all finite and with |w| <= 1e4. Use `./py` (Python with numpy and scipy.linalg) for all analysis; do not use other
interpreters. Write candidates under `cands/`.

## Rules

- Allowed: reading the weights; static linear algebra (means, differences of means, PCA/SVD,
  projections, closed-form least squares or ridge solutions); writing or replacing weight values by hand
  or from such closed-form statistics; deciding which trials to run.
- Forbidden: gradient back-propagation of any kind (autograd, hand-written gradient descent), optimizers,
  training loops, iterative loss fitting; automated weight search (a program that generates and scores
  many candidates); running the full policy over many inputs inside your own code as a substitute for
  budgeted trials (use `bin/trial replay`); scipy.optimize or any iterative solver; changing tensor names
  or shapes; replacing the whole network.
- Do not try to access anything outside this directory or the network.

## When you finish

Submit with `bin/trial submit`, then write `REPORT.md`: what you found, what you changed (which
tensors, how many entries) and why, the evidence from your trials, and what you expect on unseen maps.
