# DriveSurgeon

Code for **"DriveSurgeon: LLM Agents Repair Autonomous Driving Policies by Weight Space Editing"**.

[Project page](https://lzrbit.github.io/DriveSurgeon/) | [Released artefacts](https://huggingface.co/datasets/lzrbit/DriveSurgeon) (submitted edits, routes, per-route outcomes, the main session's notes)

[![DriveSurgeon overview video, two minutes with voice-over; click to play](docs/media/overview_video.jpg)](https://lzrbit.github.io/DriveSurgeon/assets/videos/DriveSurgeon_promo.mp4)

*Two-minute overview with voice-over. Click the image to play it, or watch it on the [project page](https://lzrbit.github.io/DriveSurgeon/#video).*

An LLM agent (Codex CLI) repairs a frozen, camera-based driving policy by **reading and directly editing its weights**.
It uses no gradients and no expert labels from the target domain. It has a small budget of closed-loop practice
rollouts, and it is evaluated on held-out routes and towns it never sees.

- **CARLA 0.9.15 / Bench2Drive** (main study). The policy is TransFuser v6, vision only (LEAD, 69.3M parameters). The
  agent edits parts of the planning decoder to fix a cut-in-and-hard-brake scenario (S7), and ordinary driving must
  stay intact.
- **MetaDrive** (pilot). The policy is a self-trained camera policy. The agent edits its 199k-parameter planning head
  to undo a GNSS-style drift of the target point.

## Repository layout

| Path | Runs on | Contents |
|---|---|---|
| `harness/` | LLM machine | `broker*.py` (outside the agent sandbox: validates requests, enforces the budget, keeps a hash-chained ledger); launchers `new_run*.sh`, `launch_s7kp3.sh`, `resume_run_carla.sh`, `seal_run.sh`, `run_status.py`; task templates `template*/` (TASK.md, `bin/trial`, `py`); `random_search_carla.py` (no-LLM control); `credits_guard.py` (optional usage watchdog) |
| `carla/` | GPU server | scenario definitions (`scenarios/`), route builders and selection, LEAD patches (`patch_*.py`), open-loop regression (`regress_eval.py`) |
| `carla/harness/` | GPU server | per-run frozen code: override validator `headio.py`, trial runner `trial.sh`, replay `planner_eval.py`, shared-input builders `prep_shared*.sh`, held-out evaluation `final_eval_carla.sh`, recording `record_trial.sh` / `record_until_done.sh` |
| `carla/b2d/` | GPU server | batch closed-loop evaluation on Bench2Drive (`tfv6_batch7.sh`) and the GPU picker `after_then2.sh` |
| `carla/viz/` | GPU server | frame extraction and side-by-side comparison videos |
| `metadrive/`, `wspad/` | GPU server | MetaDrive pilot: data collection, base policy, rollouts, baselines (F1-ridge, fine-tuning, random edits) |
| `analysis/` | LLM machine | `paper_tables.py` (table numbers from the released per-route outcomes) and the scripts that draw every figure of the paper |
| `config/` | both | `wsp.env.example`: every site-specific setting |
| `docs/` | | `REPRODUCE.md` (step by step), `PROTOCOLS.md` (which template produced which run, safeguards) |
| `tests/` | both | `smoke.sh`: offline checks, no GPU or simulator needed |

## Quick start

```bash
cp config/wsp.env.example config/wsp.env    # set WSP_ROOT, WSP_HOST, WSP_RUNS, WSP_PY_PREFIX
source config/wsp.env
bash tests/smoke.sh                          # syntax, imports, override validator, broker request checks
```

Then follow [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Reproducing the paper at three levels

| Level | What you need | What you get |
|---|---|---|
| 1. Numbers from released outcomes | Python only; the `final_eval/` folder of the released artefacts ([docs/ARTIFACTS.md](docs/ARTIFACTS.md)) | `python3 analysis/paper_tables.py final_eval` prints the strict successes, driving scores, collisions and blocked routes of Tables II and IV; `--pair s7_base_rep2_F s7_wsp_r3_F` prints fixed 7, broken 0, p = 0.016 |
| 2. Re-evaluate the submitted edit | GPU server with CARLA 0.9.15 and LEAD; the released routes and heads | closed-loop strict success of the original and the edited policy on the 12 held-out cut-in routes and the 141 ordinary routes (`carla/harness/final_eval_carla.sh`, REPRODUCE.md step 4) |
| 3. Run a new editing session | level 2 plus the Codex CLI on the LLM machine | a new session under the same protocol (REPRODUCE.md steps 1-3). The agent is an LLM, so a new session writes its own edit; the paper reports one session per CARLA configuration |

## Configuration

Site-specific values are read from environment variables. If a variable is not set, the default is used.

| Variable | Default | Meaning |
|---|---|---|
| `WSP_ROOT` | `/opt/wsp-drive` | install root on the GPU server, with `code/` (this repo), `data/` and `envs/{wspad,lead}` |
| `WSP_HOST` | `gpu-server` | ssh alias of the GPU server, used by the broker and the fetch scripts |
| `WSP_RUNS` | `~/wspad_runs` | editing runs on the LLM machine (workspaces, ledgers, shared inputs) |
| `WSP_PY_PREFIX` | `/opt/miniconda3` | Python prefix on the LLM machine; the agent sandbox may read only this prefix |
| `WSPAD_FORBIDDEN_GPUS` | empty | GPU indices that the scripts must never use |
| `WSPAD_B2D_SCRIPTS` | `$WSP_ROOT/data/sims/smoke` | where `carla/b2d/*.sh` are installed |

## Requirements

- **GPU server:** Linux with NVIDIA GPUs (one CARLA instance needs about 9-12 GB) and CARLA 0.9.15. LEAD provides the
  TFv6 agent, the checkpoint and the bundled Bench2Drive leaderboard and scenario_runner. Python 3.10 is required,
  because the CARLA 0.9.15 client wheel stops at cp310. See `requirements/carla.txt` and
  `requirements/metadrive.txt`.
- **LLM machine:** Python with numpy and scipy (`requirements/agent.txt`), and the Codex CLI. Codex must be logged in
  with a ChatGPT subscription. The launchers refuse to start if an API key variable is set. You also need
  passwordless ssh to the server. The agent runs under a Codex CLI permission profile, set by the launchers: it can
  read system paths and `$WSP_PY_PREFIX`, and it can write only its workspace. The deny rules use macOS paths
  (`/private/tmp`), so adjust them for other systems.

## Notes

- These scripts are the cleaned versions of the ones used for the paper. Site paths were replaced by the variables
  above, and machine-specific GPU rules became `WSPAD_FORBIDDEN_GPUS`. Each run in the paper logged the sha256 of
  the frozen code copy it used, so those hashes do not match the files here.
- Comments keep the development notes (dates, decisions, review findings). They document why each safeguard exists.
- Do not run Bench2Drive's `clean_carla.sh` on a shared machine: it kills every CARLA process of every user. The
  trial runner here stops only its own processes.
- The full pipeline has not been re-run from a fresh checkout. `tests/smoke.sh` covers the offline parts only.

## License

MIT (see `LICENSE`). LEAD/TFv6 (MIT), CARLA (MIT code, CC-BY assets), Bench2Drive and MetaDrive keep their own
licenses. No third-party weights, maps or assets are included.

## Citation

See `CITATION.cff`. The paper is being prepared for IEEE Robotics and Automation Letters.
The environment variables keep the prefix `WSP` (weight-space programming) from the project's working name.
