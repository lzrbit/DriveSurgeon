# Released artefacts

Files that are not code, published as the dataset https://huggingface.co/datasets/lzrbit/DriveSurgeon.

| Folder | Size | Content |
|---|---|---|
| `heads/` | 9 MB | submitted weight overrides: DriveSurgeon (`s7_wsp_r3_final.npz`, 265 changed values), scenario only, cheaper editor, random search |
| `routes/` | 1 MB | route XMLs: practice (`_P_S7KP`), 12 held-out cut-in routes (`_F_S7`), ordinary candidates (`K_cand`) |
| `final_eval/` | 0.3 MB | per-route outcomes of every held-out evaluation |
| `sessions/` | 200 MB | the five CARLA sessions: agent workspace (task, recorded features, notes, scripts, candidates), broker ledger and archive, agent event log |
| `recordings/` | 30 MB | per-step signals of the recorded re-runs behind the case-study figures |
| `videos/` | 18 MB | clips shown on the project page |

Not included: the TransFuser v6 checkpoint (get it from LEAD), CARLA, Bench2Drive, and the MetaDrive sessions (not
released yet). The dataset card describes the strings that were replaced for release;
`python3 analysis/verify_ledger.py <session>/broker/ledger.jsonl` checks a ledger's hash chain.

To re-evaluate an edit: put `routes/` under `$WSP_ROOT/data/sims/wspad_routes/`, a head under
`$WSP_ROOT/data/outputs/final_eval/cands/`, then follow step 4 of `REPRODUCE.md`.
