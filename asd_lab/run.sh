#!/bin/bash
# Run asd_lab/detect.py on one job, with a hard RAM cap and only a free GPU (as lipsync/run.sh does).
#   bash asd_lab/run.sh <job dir>
set -euo pipefail
VENV=/data1/pratyaymishra_data/latentsync/venv
HERE=$(cd "$(dirname "$0")" && pwd)
MEM_MAX=${LIPSYNC_MEM_MAX:-12G}

# started from the server, the environment may lack the user's systemd bus
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

BUSY=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u)
GPU=""
while IFS=', ' read -r idx bus free; do
  if ! grep -qiF "$bus" <<<"$BUSY" && [ "$free" -ge 8000 ]; then GPU=$idx; break; fi
done < <(nvidia-smi --query-gpu=index,pci.bus_id,memory.free --format=csv,noheader,nounits)
[ -n "$GPU" ] || { echo "no free GPU (every GPU has other processes or < 8 GB free)" >&2; exit 1; }
echo "asd_lab: GPU $GPU, RAM cap $MEM_MAX" >&2

exec systemd-run --user --scope --quiet -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
  env PATH="$VENV/bin:$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 \
  "$VENV/bin/python" "$HERE/detect.py" "$@"
