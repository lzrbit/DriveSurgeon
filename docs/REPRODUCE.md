# Reproducing the CARLA study

Two machines: a **GPU server** (CARLA, LEAD/TFv6, rollouts, evaluation) and an **LLM machine** (Codex CLI, the
broker, the agent sandbox; tested on macOS). They talk over ssh only. Both use `config/wsp.env` (copy
`config/wsp.env.example`). All numbers below are from the paper; re-runs of the LLM sessions will not reproduce the
exact edits, because the agent is not deterministic.

## 0. Install

GPU server (Linux, NVIDIA GPU with >= 24 GB, CARLA needs about 9-12 GB per instance):

```bash
git clone <this repo> $WSP_ROOT/code && cd $WSP_ROOT/code && cp config/wsp.env.example config/wsp.env  # edit
source env.sh
# CARLA 0.9.15 -> $WSP_ROOT/data/sims/CARLA_0.9.15 (Town01-05 and Town10HD are enough)
# LEAD + TFv6 vision-only checkpoint (https://github.com/kesai-labs/lead):
#   code -> $WSP_ROOT/data/sims/lead, checkpoint -> $WSP_ROOT/data/checkpoints/tfv6_visiononly/model_0030_0.pth
#   environment -> $WSP_ROOT/envs/lead (Python 3.10), see requirements/carla.txt
# carla_garage lb1_split routes (commit 48e6a6d) -> $WSP_ROOT/data/datasets/lb1_split_48e6a6d/lb1_split
```

Patch LEAD (each patch is idempotent, keeps a backup, and is a no-op unless its environment variable is set):

```bash
L=$WSP_ROOT/data/sims/lead/lead/inference/open_loop_inference.py
python -I carla/patch_head_override.py $L      # WSPAD_HEAD_OVERRIDE=<head.npz>: replace the editable tensors
python -I carla/harness/patch_loader_v2.py     # route the override through the validator carla/harness/headio.py
python -I carla/patch_planner_dump.py $L       # WSPAD_DUMP_PLANNER=<dir>: decoder inputs for replay and regression
python -I carla/patch_light_dump.py $L         # WSPAD_DUMP_LIGHT=<dir>: per-step signals for figures/videos (optional)
```

Install the self-built scenarios and the batch runners:

```bash
for f in carla/scenarios/wspad_*.py; do
  ln -sf $PWD/$f $WSP_ROOT/data/sims/lead/3rd_party/Bench2Drive/scenario_runner/srunner/scenarios/; done
mkdir -p $WSP_ROOT/data/sims/smoke && cp carla/b2d/*.sh $WSP_ROOT/data/sims/smoke/   # or set WSPAD_B2D_SCRIPTS
```

LLM machine: Python with numpy/scipy under `$WSP_PY_PREFIX` (requirements/agent.txt), Codex CLI logged in with a
ChatGPT subscription (`codex login status` must say "Logged in using ChatGPT"; no API key in the environment), and
passwordless ssh to `$WSP_HOST`.

## 1. Routes and the target scenario (server)

```bash
bash carla/with_nullrhi_carla.sh 36100 carla/build_s67_routes.py --port 36100 \
    --out $DATA_ROOT/sims/wspad_routes/_s67_v1                       # S6/S7 routes on practice and held-out towns
# run the base policy and the PDM-Lite expert on these routes (carla/b2d/tfv6_batch7.sh), then
python -I carla/select67.py                                          # selection record: P (14 practice), F (12 held-out)
python -I carla/make_keep_candidates.py --n 160 --out $DATA_ROOT/sims/wspad_routes/K_cand \
    --exclude-from $DATA_ROOT/sims/wspad_routes/S*/manifest.json     # ordinary routes: K (141 kept) and KP (20)
```

Strict success = route completed with no infraction except `min_speed`. Base and expert rollouts use
`carla/b2d/tfv6_batch7.sh` through `carla/b2d/after_then2.sh` (picks a GPU with enough free memory).

## 2. Shared agent inputs (server -> LLM machine)

```bash
bash carla/harness/prep_shared_s7kp3.sh carla_s7kp3      # on the server: base head, routes, replay frames, SHA256SUMS
bash harness/fetch_shared_carla.sh carla_s7kp3           # on the LLM machine: copies and verifies them
```

The regression limits (`regress_limits.json` in the shared folder) must be fixed before the first real session;
`carla/make_head_perturbation.py` + `carla/regress_eval.py` produce the graded perturbations they are set from.

## 3. Editing session (LLM machine)

```bash
source config/wsp.env
bash harness/launch_s7kp3.sh carla_s7kp3_wsp_r3 gpt-6-astra high     # r3 setting; see docs/PROTOCOLS.md for r1/r2
python3 harness/run_status.py carla_s7kp3_wsp_r3                     # progress, budget, ledger check
bash harness/seal_run.sh carla_s7kp3_wsp_r3                          # stop and archive (also on budget exhaustion)
```

The agent sees only `$WSP_RUNS/<run>/workspace` (TASK.md, head_base.npz, replay data, `bin/trial`). Every rollout,
replay and submission goes through the broker, which validates it, enforces the budget and logs it.
Random-search control with the same budget and gate: create a run with
`WSPAD_DRY=1 WSPAD_CONDITION=random_search` and the r3 variables of `harness/launch_s7kp3.sh`, then run
`python3 harness/random_search_carla.py $WSP_RUNS/<run>/workspace [seed]` (no LLM).

## 4. Held-out evaluation (server)

```bash
F_DIR=$DATA_ROOT/sims/wspad_routes/_F_S7 bash carla/harness/final_eval_carla.sh <submitted_head.npz> r3 F
bash carla/harness/final_eval_carla.sh <submitted_head.npz> r3 K
```

Report both: the edit must fix the new task (F) and must not break ordinary driving (K).

## 5. Recordings, figures and videos (optional)

```bash
# server: re-run routes with LEAD's demo video and the light dump; retries routes whose CARLA instance died
bash carla/harness/record_until_done.sh <head.npz|base> <routes_dir> <allowed_list> S7_h_11,S7_h_08 \
    $DATA_ROOT/outputs/recordings/rec_r3_F 2
python carla/viz/make_pair_video.py --route S7_h_11 --left rec_base_F "Original policy" \
    --right rec_r3_F "Edited policy" --out S7_h_11.mp4
# LLM machine: pull the small files and draw the paper figures (see analysis/README.md)
bash analysis/rec_sync.sh && python3 analysis/rec_summary.py && python3 analysis/make_fig4.py cutin
```
