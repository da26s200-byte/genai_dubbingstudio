#!/bin/bash
# Pause-split preview app (pause_app/), beside the studio (run_app.sh, port 8000)
cd "$(dirname "$0")"
source venv/bin/activate
export HF_TOKEN=${HF_TOKEN:-$(sed -n 's/^hf - //p' keys.txt)}

# r restarts the server (picks up code changes; a run in progress is interrupted), Ctrl+C stops it
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null; exit' INT TERM
while true; do
  uvicorn pause_app.server:app --host 0.0.0.0 --port ${PORT:-8010} &
  pid=$!
  echo "[press r to reload]"
  if [ -t 0 ]; then
    while read -rsn1 key; do [ "$key" = r ] && break; done
  else
    wait $pid; exit
  fi
  echo "[reloading]"
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
done
