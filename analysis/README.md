# Tables and figures of the paper

## Tables

```bash
python3 analysis/paper_tables.py <artefacts>/final_eval                      # one line per evaluation
python3 analysis/paper_tables.py <artefacts>/final_eval --pair s7_base_rep2_F s7_wsp_r3_F
```

| Folder | Paper |
|---|---|
| `s7_base_rep2_F` | original policy, held-out cut-in routes |
| `s7_rand_r1_F` | random search |
| `s7_wsp_r1_F`, `_rep2_F`, `_K` | WSP, scenario only (pass 1, pass 2, ordinary routes) |
| `s7_wsp_r3_F`, `_rep2_F`, `_K` | DriveSurgeon |
| `s7_wsp_r4_F`, `_rep2_F`, `_K` | DriveSurgeon, cheaper editor |
| `*_ne`, `*_ne2` | re-runs of routes whose simulator died before scoring; merged automatically |
| `s7_base_rep*_K*`, `*_Krep*` | re-runs of the failed ordinary routes (original policy and edit) |

## Figures

Run from a directory that holds `paper/data`, `paper/figs_src` and `paper/overleaf/figures` (the scripts use these
relative paths). Vector schematics need only matplotlib; the data figures need the files listed below.

| Script | Figure | Inputs |
|---|---|---|
| `make_fig1.py` | Fig. 1 teaser | two video frames (`carla/viz/extract_frames.py`), `logo.pdf` |
| `make_fig2_method.py` | Fig. 2 method | one video frame |
| `make_fig3_steps.py` | Fig. 3 the three steps on the main session | the session folder (`$WSP_RUNS/carla_s7kp3_wsp_r3`) |
| `paper_maps.py` (server) + `make_fig3.py` | Fig. 4 setup and maps | CARLA OpenDRIVE files, route XMLs |
| `make_fig_stats.py` | Fig. 5 statistics | numbers of Tables II and III (written in the script) |
| `make_fig4.py cutin` / `retention` | Figs. 6 and 7 case studies | recorded re-runs (`rec_sync.sh`, `rec_summary.py`) |

`figstyle.py` holds the shared style and palette, `schem.py` the vector drawing helpers (icons: Lucide, ISC licence,
in `icons_lucide/`). `recdata.py` loads the per-step dumps and computes `p_stop`, the activation of the edited unit
and the gap to the other car. `session_timeline.py` prints a compact timeline of a Codex session log.
