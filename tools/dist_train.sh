#!/usr/bin/env bash

# Usage:
#   ./tools/dist_train.sh projects/configs/fgkd.py 8

CONFIG=$1
GPUS=$2

if [ -z "$CONFIG" ] || [ -z "$GPUS" ]; then
  echo "Usage: $0 CONFIG GPUS"
  echo "Example: $0 projects/configs/fgkd.py 8"
  exit 1
fi

PYTHON=${PYTHON:-python3}
export OMP_NUM_THREADS=1

$PYTHON -m torch.distributed.run \
  --nproc_per_node=$GPUS \
  --master_port=$((12000 + RANDOM % 20000)) \
  train.py --config $CONFIG --launcher pytorch
