#!/usr/bin/env bash
# Prove that a backup archive is complete and restorable before trusting it.
#
# Usage, from the deployment root:
#   deploy/restore_drill.sh
#   deploy/restore_drill.sh /srv/backups/geocontextualize/state-YYYYmmddTHHMMSSZ.tar.gz
#
# This does not touch production. It extracts the archive to a temporary
# directory, validates the JSON workspace, and reports the volume contents.
set -euo pipefail

backup_dir="${BACKUP_DIR:-/srv/backups/geocontextualize}"
archive="${1:-$(ls -1t "$backup_dir"/state-*.tar.gz 2>/dev/null | head -1 || true)}"

if [[ -z "${archive}" || ! -f "${archive}" ]]; then
  echo "No backup archive found in ${backup_dir}" >&2
  exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

echo "Archive: ${archive}"
tar -xzf "${archive}" -C "${tmp}"

workspace_json="${tmp}/usage/workspace.json"
if [[ ! -f "${workspace_json}" ]]; then
  echo "FAIL: usage/workspace.json is missing from the archive" >&2
  exit 1
fi

python3 - "${workspace_json}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    data = json.load(stream)

if not isinstance(data, dict):
    raise SystemExit("FAIL: workspace.json is not a JSON object")

print(
    "workspace.json OK: "
    f"orgs={len(data.get('orgs', {}))} "
    f"users={len(data.get('users', {}))} "
    f"projects={len(data.get('projects', {}))} "
    f"api_keys={len(data.get('api_keys', {}))}"
)
PY

cache_count="$(find "${tmp}/rainfall-cache" -type f 2>/dev/null | wc -l)"
echo "rainfall-cache files: ${cache_count}"

echo "Restore drill PASSED: archive is readable and the workspace parses."