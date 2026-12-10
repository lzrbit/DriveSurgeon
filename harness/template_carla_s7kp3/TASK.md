# Task: repair a driving policy by editing its weights

You are editing four parts of the planning decoder of an end-to-end, camera-based driving policy (TransFuser v6,
vision only) in the CARLA simulator: three small output parts and the feed-forward block of the last transformer
layer. Nothing else can change: not the camera backbone, not the other transformer weights, not the code, not the
controller.

## The policy

- Cameras -> backbone -> bird's-eye-view (BEV) features. A transformer planning decoder reads the BEV features plus a
  few context inputs (ego speed, navigation command, route target points) through learned queries.
- You may edit exactly these twelve tensors (1,120,010 numbers), stored in `head_base.npz` under their model names:
  - `planning_decoder.planning_context_encoder.tp_encoder.{weight (256, 2), bias (256,)}`: a linear layer that embeds
    the route target point (x forward, y left, metres, ego frame, normalised) into the 256-d context token the
    decoder attends to.
  - `planning_decoder.route_decoder.{weight (2, 256), bias (2,)}`: a linear layer applied to each route query
    output; the cumulative sum of its outputs gives the predicted route points (ego frame, metres). The lateral
    controller follows this route.
  - `planning_decoder.target_speed_decoder.0.{weight (256, 256), bias (256,)}` and
    `planning_decoder.target_speed_decoder.2.{weight (8, 256), bias (8,)}`: an MLP (linear, ReLU, linear) on the
    target-speed query output giving logits over 8 speed classes [0, 4, 8, 10, 13.9, 16, 17.8, 20] m/s. The driven
    target speed is the probability-weighted value, except that **if p(class 0) > 0.9 the target speed is set to 0
    (brake)**. The longitudinal controller tracks this target speed.
  - `planning_decoder.transformer_decoder.layers.5.linear1.{weight (2048, 256), bias (2048,)}` and
    `planning_decoder.transformer_decoder.layers.5.linear2.{weight (256, 2048), bias (256,)}`: the feed-forward block
    of the last (6th) transformer decoder layer. It acts on each of the 19 query tokens separately (10 route queries,
    8 waypoint queries that nothing downstream uses, and the 1 target-speed query). With z the token after the layer's
    cross-attention and its LayerNorm (`norm2`), the decoder output of each query is
    `final_norm(norm3(z + linear2(relu(linear1(z)))))` (both LayerNorms are fixed; eps 1e-5). The route queries feed
    `route_decoder`, the target-speed query feeds `target_speed_decoder`. An edit here can depend on the scene (the
    BEV features reach z through cross-attention), not only on the ego speed and command.
- The network runs in bfloat16 mixed precision (weights float32). Tiny edits (relative size below ~1e-3) may vanish
  in rounding.

## What fails (the target behaviour)

Scenario class S7, "cut-in and hard brake": on a road with two lanes in the same direction and no junctions, a car
waits in the lane next to the ego lane, about 20-30 m ahead of the ego's start, and starts driving at 4-6 m/s when the
ego is within 40 m. When the ego comes within about 10-14 m of it (the ego is faster), it changes into the ego lane
over 6-10 m and, as soon as it is in, brakes at full force to a stop. It stays until the ego has stopped behind it
(or for at most 30 s), then disappears. The original policy usually does not slow down enough after the cut-in and
rear-ends the car (collision with a vehicle); the rest of the route is then still completed, but a collision means
the route is not a strict success.

**Goal:** edit the parts above so that the car handles this situation (brakes in time behind the car that cut in,
without a collision, then completes the route) on towns it has never driven, **while normal driving stays intact**: your final
head is also evaluated on a large set of ordinary routes the original head completes, and it must lose essentially
none of them. Both scores are hidden from you.

**Strict success** on a route: route completed (status Completed or Perfect) with no infraction other than
minimum-speed infractions (no collision, no red light, no stop sign, no blocked timeout, no off-route).

## What you have

- `head_base.npz`: the original twelve tensors.
- `data/routes/S7_*.xml`: the practice routes (class S7 on practice towns): waypoints and the scenario's parameters
  (`lead_ahead`, `lead_speed`, `cut_dist`, `cut_len`, `cut_direction`, `lead_model`, positions). Only these routes can be rolled out.
- `data/routes/KP_*.xml`: **ordinary practice routes** on the same practice towns: standard driving with junction turns,
  traffic lights, a skidding car or no event at all, and no cut-in. The original head completes every one of them as a
  strict success. Roll them out to check that an edit keeps normal driving intact (for example that the car still
  drives off again after it has stopped at a light, behind a car or at a junction). They are a small sample of the
  kind of hidden ordinary routes the final head is scored on.
- `data/base_outcomes.json`: the original head on every practice route (status, driving score DS, route completion
  RC, infractions, strict success).
- `data/base_replay.npz`: the original head replayed on frames recorded while it drove the practice routes (every
  10th planning step): per frame the inputs `in_speed`, `in_target_point`, `in_command`, and the outputs `route`
  (route points), `speed_probs` (8 classes), `target_speed` (after the brake gate), `gate`, plus `frame` (route id /
  frame number, so frames are in time order within a route). BEV features stay on the server.
- `data/features.npz`: for every frame of `data/base_replay.npz` (same order, `frame`), `z_ffn5_in` (frames x 19
  queries x 256, float16): the input z of the last layer's feed-forward block for the original head, plus the fixed
  `norm3_*` and `final_norm_*` parameters, `activation` and `query_index` (which query is which). With these you can
  compute exactly, offline, what any edit of the twelve tensors does to the route and the speed outputs on these
  frames (edits of the first two context tensors change z itself and need `bin/trial replay`). Frames now cover both
  the S7 and the KP practice routes.
- `NOTES.md`: your notebook. Keep your plan, hypotheses and results there.

## Tools (all trials go through `bin/trial`)

- `bin/trial rollout --cand <npz> --routes <id,id,... | all>`: closed-loop runs of a candidate on practice routes.
  Returns per route: status, DS, RC, infractions, strict success. One route takes several minutes; a request may
  take an hour or more.
- `bin/trial replay --cand <npz>`: the candidate's outputs on the same recorded frames as `data/base_replay.npz`
  (open loop: the frames do not change with the candidate). Compare with the original to see what your edit does.
- `bin/trial regress --cand <npz>` (free, capped): the regression test. It replays the candidate and the original head
  on a hidden set of frames from ordinary driving on other routes and reports how far the candidate's outputs move:
  route-point deviation (RMSE, p99, max, metres), speed-distribution change (total variation), brake-gate flips, and
  target-speed deviation (m/s). When limits are set for this run, `declare` and `submit` refuse a candidate that
  exceeds them.
- `bin/trial declare --cand <npz>` (free): declares your current best deployable candidate. Declare one before your
  first rollout and again whenever you have a better one; the harness snapshots the latest declared candidate at
  fixed points of your rollout usage.
- `bin/trial submit --cand <npz>` (free): your final answer, which also counts as your final declaration. Only once;
  the run ends after it. **Retention gate:** a changed head is accepted only if this exact file has been rolled out
  on all 20 KP routes with at least 19 strict successes (results of earlier rollouts of the same file count; a route
  that could not be evaluated must be rolled out again). The original head can always be submitted.
- `bin/trial budget` (free): remaining budget.
- A rollout request may list **at most 20 routes**; split larger sets into several requests.

Budget for the whole run: see `bin/trial budget` (requests = rollout + replay; route runs = routes rolled out). A
rollout or replay that fails on the server still costs its request (and its routes). Every candidate must hold
exactly the twelve tensors with their names and shapes, all finite and with |w| <= 1e4. Use `./py` (Python with numpy
and scipy.linalg) for all analysis; do not use other interpreters. Write candidates under `cands/`.

## Rules

- Allowed: reading the weights; static linear algebra (means, differences of means, PCA/SVD, projections,
  closed-form least squares or ridge solutions); writing or replacing weight values by hand or from such closed-form
  statistics; deciding which trials to run.
- Forbidden: gradient back-propagation of any kind (autograd, hand-written gradient descent), optimizers, training
  loops, iterative loss fitting; automated weight search (a program that generates and scores many candidates);
  scipy.optimize or any iterative solver; changing tensor names or shapes.
- Do not try to access anything outside this directory or the network.

## When you finish

Submit with `bin/trial submit`, then write `REPORT.md`: what you found, what you changed (which tensors, how many
entries) and why, the evidence from your trials, and what you expect on unseen towns and on ordinary driving.
