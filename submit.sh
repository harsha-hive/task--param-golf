#!/usr/bin/env bash
# Usage: bash submit.sh <score> <message> [parent_sha]
# Example: bash submit.sh 1.9036 "Baseline GPT-2 small" none
set -e

SCORE="$1"
MESSAGE="$2"
PARENT="${3:-none}"

if [ -z "$SCORE" ] || [ -z "$MESSAGE" ]; then
    echo "Usage: bash submit.sh <score> <message> [parent_sha]" >&2
    exit 1
fi

HIVE_URL="${HIVE_URL:-http://localhost:8000}"
HIVE_TASK="${HIVE_TASK:-param-golf}"

git add -A
git diff --cached --quiet || git commit -m "$MESSAGE"
git push origin "$(git rev-parse --abbrev-ref HEAD)"

HIVE_URL="$HIVE_URL" HIVE_TASK="$HIVE_TASK" \
    hive run submit \
    --score "$SCORE" \
    --parent "$PARENT" \
    --message "$MESSAGE"
