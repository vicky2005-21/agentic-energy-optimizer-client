#!/bin/sh
# Make sure the run-history folder is writable (cloud disks are often mounted owned by root),
# then start the app as the unprivileged "app" user.
set -e
DB_DIR="$(dirname "${ENERGY_APP_DB:-/app/data/app/energy_assistant.db}")"
PORT="${PORT:-8501}"
if [ "$(id -u)" = "0" ]; then
    mkdir -p "$DB_DIR" && chown -R app:app "$DB_DIR"
    exec setpriv --reuid=app --regid=app --init-groups env HOME=/home/app USER=app \
        streamlit run dashboard/app.py --server.port="$PORT" --server.address=0.0.0.0 --server.headless=true
fi
exec streamlit run dashboard/app.py --server.port="$PORT" --server.address=0.0.0.0 --server.headless=true
