#!/bin/sh
# Crée la base SQLite d'exemple si elle n'existe pas encore, pour que
# `docker compose up` donne un agent immédiatement fonctionnel.
set -e

if [ ! -f /app/data/sample.db ]; then
  echo "→ Base de données absente, création..."
  python src/db/setup_sample_db.py
fi

exec "$@"
