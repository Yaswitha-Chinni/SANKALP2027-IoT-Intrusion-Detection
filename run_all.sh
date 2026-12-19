#!/usr/bin/env bash
# Usage: bash run_all.sh /path/to/CICIoT2023_CSV.zip
# (If your download is split into CSV.part001.. files, first: cat CSV.part00* > CSV.zip)
set -e
ZIP="$1"; mkdir -p data/sample results
python src/sample_data.py "$ZIP" 0 400 data/sample 4000        # order-preserving subsample, streamed from the zip
python src/sample_data.py "$ZIP" 1 5   data/sample 40000       # denser sampling of the 4 benign files
python src/build_dataset.py
for m in LR RF HGB; do
  for s in 0 1 2; do python src/run_exp.py $m R $s; done
  for p in T S; do python src/run_exp.py $m $p 0; done
done
for s in 0 1 2; do python src/run_exp.py HGB P $s; done
for p in R T S; do python src/run_exp.py HGB $p 0 dedup; done
python src/gate.py
python src/analyze.py
