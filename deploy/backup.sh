#!/usr/bin/env bash
# Snapshot the file-based state that has no other copy.
#
# Usage, from the deployment root:
#   deploy/backup.sh /srv/backups/geocontextualize
#
# The two volumes hold the workspace (users, sessions, projects), leads, jobs,
# usage events and the rainfall/NDVI/land-cover cache. There is no database and
# no replica, so this archive is the only recovery point. A restore drill is
# part of the job: untar into a throwaway directory and open workspace.json
# before trusting a new schedule.
set -euo pipefail

destination="${1:-/srv/backups/geocontextualize}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$destination"

# Docker volumes are addressed by name so this works from the host without
# knowing the compose project directory. `.usage` is the workspace state;
# `.rainfall-cache` is the computed evidence and tiles.
archive="$destination/state-$stamp.tar.gz"
docker run --rm \
  -v "${COMPOSE_PROJECT_NAME:-geocontextualize}_usage-events:/state/usage:ro" \
  -v "${COMPOSE_PROJECT_NAME:-geocontextualize}_rainfall-cache:/state/rainfall-cache:ro" \
  -v "$destination":/backup \
  alpine:3.20 \
  tar -czf "/backup/$(basename "$archive")" -C /state usage rainfall-cache

# Keep fourteen daily archives. This is a retention floor, not a backup policy:
# copy the newest archive off the droplet (Spaces, another host, a laptop) or a
# disk failure takes the originals and the copies together.
find "$destination" -maxdepth 1 -type f -name 'state-*.tar.gz' -mtime +14 -delete
ls -1t "$destination"/state-*.tar.gz | head -14
