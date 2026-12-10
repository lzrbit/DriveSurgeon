# Released artefacts

Files that are not code, published as the dataset https://huggingface.co/datasets/lzrbit/DriveSurgeon.

| Folder | Size | Content |
|---|---|---|
| `heads/` | 9 MB | submitted weight overrides: `s7_wsp_r3_final.npz` (DriveSurgeon, 265 changed values), `s7_wsp_r1_final.npz` (scenario only), `s7_wsp_r4_final.npz` (cheaper editor), `s7_rand_r1_final.npz` (random search) |
| `routes/` | 0.7 MB | route XMLs: `_P_S7KP` (practice: cut-in and ordinary), `_F_S7` (12 held-out cut-in), `K_cand` (ordinary candidates; each evaluation's `routes.txt` lists the 141 used) |
| `final_eval/` | 0.3 MB | per-route outcomes of every held-out evaluation (`outcomes.json`, `routes.txt`) |
| `session_r3/` | 50 KB | the main session: task text, the agent's notes and report, and the scripts it wrote (`scene_edit.py` computes the submitted edit) |

Not included: the TransFuser v6 checkpoint (get it from LEAD), CARLA, Bench2Drive. The MetaDrive policies, test seeds
and session logs, the full broker ledgers and the recorded videos are larger and will be added as a separate dataset.

To re-evaluate an edit: put `routes/` under `$WSP_ROOT/data/sims/wspad_routes/`, a head under
`$WSP_ROOT/data/outputs/final_eval/cands/`, then follow step 4 of `REPRODUCE.md`.
