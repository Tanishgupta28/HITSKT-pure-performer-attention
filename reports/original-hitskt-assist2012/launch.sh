#!/bin/bash
set -euo pipefail
cd /workspace/Hitskt/HITSKT-pure-performer-attention
export R=/workspace/hitskt-recovery W=/workspace/hitskt-recovery/cla-joint-resumed
export O=$R/original-hitskt A=$R/original-assist2012 P=$PWD
export PATH="$R/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True

exec python -B -u "$O/main.py" --dataset=assist2012 --epoch_num=100 --batch_size=64 --session_size=16 --action_size=64 --embedding_size=256 --learning_rate=5e-5 --d_inner=2048 --n_layers=1 --n_head=4 --d_k=64 --d_v=64 --dropout=0.1 --seed=42 "$@"
