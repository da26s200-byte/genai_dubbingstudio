#!/bin/bash
# Voice check app (voice_app/), beside the studio (run_app.sh, port 8000)
cd "$(dirname "$0")"
source venv/bin/activate

# r restarts the server (picks up code changes), Ctrl+C stops it
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null; exit' INT TERM
while true; do
  uvicorn voice_app.server:app --host 0.0.0.0 --port ${PORT:-8020} &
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
