# Random Splits Hide Temporal Failure — CICIoT2023 evaluation-validity study

Code to reproduce the paper's results: random vs. chronological vs. segment-held-out evaluation of
ML intrusion detectors on CICIoT2023, plus a three-way safety gate (allow / review / auto-block).

## Data
Not redistributed. Download the per-capture **CSV** release of CICIoT2023 (Canadian Institute for Cybersecurity)
and pass the zip to `run_all.sh`. The release has no timestamps and no label column: the label is the folder
name and "time" is capture order (segment number, then row position).

## Reproduce
    pip install -r requirements.txt
    bash run_all.sh /path/to/CSV.zip      # ~15 min on 1 CPU, ~3 GB RAM; raw data is streamed, never extracted

## Layout
- `src/sample_data.py` streams the zip; order-preserving systematic subsample per file
- `src/build_dataset.py` per-attack-type cap, cleaning, chronological (T) and segment (S) split labels
- `src/run_exp.py` models LR/RF/HGB; protocols R (random), T, S, P (past-only control); optional duplicate removal
- `src/gate.py` safety-gate calibration and evaluation; `src/analyze.py` tables and figures
- `results/` summary CSV/JSON and figures; `paper/` LaTeX source (IEEE conference template)

## Limitations (see paper)
Capture order assumed from segment numbering; subsample of the full corpus; single dataset; untuned models.
