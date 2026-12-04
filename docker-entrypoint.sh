#!/bin/sh
set -e

# Run database migrations with Alembic if DATABASE_URL is available
# and this is not the standalone mock project api
if [ -n "$DATABASE_URL" ] && ! echo "$*" | grep -q "project_api_mock"; then
    echo "==> Running Alembic migrations (alembic upgrade head)..."
    alembic upgrade head
    echo "==> Alembic migrations applied successfully."
fi

# Execute CMD arguments or default to uvicorn configured via .env
if [ $# -eq 0 ]; then
    echo "==> Starting AI Assistant backend on ${BACKEND_HOST:-0.0.0.0}:${BACKEND_PORT:-8001}..."
    exec uvicorn src.main:app --host "${BACKEND_HOST:-0.0.0.0}" --port "${BACKEND_PORT:-8001}" --reload
else
    echo "==> Starting service with command: $*"
    exec "$@"
fi
