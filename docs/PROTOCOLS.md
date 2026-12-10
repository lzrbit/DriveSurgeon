# Task protocols and the runs they produced

Each editing session copies one task template (`harness/template*/`) into a fresh workspace. The template fixes what
the agent may edit, what it sees, its budget and the submission gate. The shared inputs (base head, practice routes,
recorded frames) are prepared on the server by the matching `carla/harness/prep_shared*.sh` and fetched with
`harness/fetch_shared_carla.sh <tag>`.

## CARLA / TFv6

| Paper name | Template | Shared tag | Editable | Practice routes | Submission gate | Launcher |
|---|---|---|---|---|---|---|
| (pilot, S3, dropped) | `template_carla` | `carla_s3` | 8 tensors | S3 | none | `new_run_carla.sh` |
| r1 "scenario only" | `template_carla_s7` | `carla_s7` | 8 tensors, 69,130 numbers | P (14 S7) | none | `WSPAD_TAG=carla_s7 WSPAD_TEMPLATE=template_carla_s7 new_run_carla.sh` |
| r2 "+ ordinary routes" | `template_carla_s7kp` | `carla_s7kp` | 8 tensors | P + KP (20 ordinary) | KP | `WSPAD_TAG=carla_s7kp WSPAD_TEMPLATE=template_carla_s7kp new_run_carla.sh` |
| r3 "full", r4 "cheaper editor" | `template_carla_s7kp3` | `carla_s7kp3` | 12 tensors, 1,120,010 numbers (adds the last decoder FFN) + recorded decoder features | P + KP | >= 19/20 strict on KP | `launch_s7kp3.sh` |
| random search (control) | - | `carla_s7kp3` | same as r3 | same budget | same gate | `random_search_carla.py` |

Held-out evaluation for every submitted head: `carla/harness/final_eval_carla.sh <head> <tag> F` (12 held-out S7 routes,
Town05/Town10HD) and `... K` (141 ordinary routes). A route counts as a success only if it is completed with no
infraction except `min_speed` ("strict success").

## MetaDrive pilot

| Protocol | Template | Broker | Notes |
|---|---|---|---|
| E2 | `template` | `broker.py` | edit the 199k-parameter planning head under target-point drift |
| E8 | `template` (`WSPAD_CLEAN_PRACTICE=1 new_run.sh`) | `broker.py` | practice rollouts may also use a clean target point (sigma 0) |
| E9 | `template` (`WSPAD_RETENTION=1 new_run.sh`) | `broker_v23.py` | "retention first": a free regression test against the original policy's behaviour (implies E8 and the v2.2 harness fixes) |

Baselines: `metadrive/f1_ridge.py` (F1-ridge), scripted gates, `metadrive/train_head.py` / `run_baselines.sh`
(F3 fine-tuning), `metadrive/random_edits.py` (random edits). The MetaDrive test pool was also used to set the
regression thresholds, so the pilot comparisons are exploratory.

## Safeguards (all protocols)

- The broker runs **outside** the agent sandbox. The agent can only write files in its workspace and call `bin/trial`,
  which talks to the broker through a request file. The broker validates every request (tensor keys, shapes, finite
  values, |w| bound), enforces the budget and keeps a hash-chained ledger (`broker/ledger.jsonl`).
- The server code is frozen per run (`outputs/runs/<run_id>/code`, sha256 in the run metadata).
- Codex runs with a ChatGPT subscription login only. The launchers refuse to start when `OPENAI_API_KEY`,
  `CODEX_API_KEY`, `CODEX_ACCESS_TOKEN` or `ANTHROPIC_API_KEY` is set, and unset them for the agent process.
- `harness/credits_guard.py` (optional) stops a session before the usage credits fall below a floor that the user
  writes in `$WSP_RUNS/_lanes/CREDITS_ALLOWED.json`.
- The CARLA trial runner (`carla/harness/trial.sh`) kills only the processes it started and the CARLA servers on its own ports. Do **not** use Bench2Drive's `clean_carla.sh` on a
  shared machine: it kills every CARLA process of every user.
