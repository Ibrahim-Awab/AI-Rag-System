#!/usr/bin/env bash
# Developer commands for DocQA. Usage: ./dev.sh <command>
#
#   setup   create the Python venv, install backend + frontend dependencies, create env files
#   start   run backend (:8000) and frontend (:3000) together; Ctrl+C stops both
#   test    backend tests + frontend lint and type check
#   e2e     end-to-end browser test (needs `./dev.sh start` running in another terminal)
#   eval    retrieval experiment on the evaluation corpus (isolated, in-memory index)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="$ROOT/backend"
FRONTEND="$ROOT/frontend"
PY="$BACKEND/.venv/bin/python"

need_venv() {
  [[ -x "$PY" ]] || { echo "Backend not set up yet — run: ./dev.sh setup" >&2; exit 1; }
}

case "${1:-help}" in
  setup)
    echo "==> Backend"
    if [[ ! -x "$PY" ]]; then
      python3 -m venv "$BACKEND/.venv" || {
        echo "Could not create a virtualenv. On Debian/Ubuntu: sudo apt install python3.12-venv" >&2; exit 1; }
    fi
    "$PY" -m pip install --upgrade pip
    # CPU-only PyTorch first, otherwise pip downloads the multi-GB CUDA build.
    "$PY" -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    "$PY" -m pip install -r "$BACKEND/requirements.txt"
    [[ -f "$BACKEND/.env" ]] || { cp "$BACKEND/.env.example" "$BACKEND/.env"; echo "Created backend/.env — set OPENAI_API_KEY there."; }
    echo "==> Frontend"
    (cd "$FRONTEND" && npm ci --no-audit --no-fund)
    [[ -f "$FRONTEND/.env.local" ]] || cp "$FRONTEND/.env.local.example" "$FRONTEND/.env.local"
    echo "Done. Next: ./dev.sh start"
    ;;

  start)
    need_venv
    (cd "$BACKEND" && exec "$PY" -m uvicorn app.main:app --reload --port 8000) &
    BACKEND_PID=$!
    (cd "$FRONTEND" && exec npm run dev) &
    FRONTEND_PID=$!
    trap 'kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; wait 2>/dev/null' INT TERM EXIT
    echo "Backend: http://localhost:8000/docs   Frontend: http://localhost:3000   (Ctrl+C to stop)"
    wait
    ;;

  test)
    need_venv
    (cd "$BACKEND" && "$PY" -m pytest)
    (cd "$FRONTEND" && npm run lint && npx next typegen >/dev/null && npx tsc --noEmit)
    echo "All checks passed."
    ;;

  e2e)
    (cd "$FRONTEND" && npm run e2e)
    ;;

  eval)
    need_venv
    [[ -n "$(ls -A "$BACKEND/evaluation/corpus" 2>/dev/null)" ]] || (cd "$BACKEND" && "$PY" evaluation/build_corpus.py)
    (cd "$BACKEND" && "$PY" scripts/evaluate.py "${@:2}")
    ;;

  *)
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    ;;
esac
