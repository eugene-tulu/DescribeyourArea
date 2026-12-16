# Backup and restore drill

The stack has no database and no replica. Workspace state, leads, jobs, usage
events, and computed evidence/tiles live in two Docker volumes on one disk.
`deploy/backup.sh` is the recovery point; `deploy/restore_drill.sh` proves it
before anyone trusts a schedule.

## Backup

Run from the deployment root, with the stack running:

```bash
sudo deploy/backup.sh /srv/backups/geocontextualize
```

The script tars `geocontextualize_usage-events` and
`geocontextualize_rainfall-cache` into one archive and keeps 14 daily copies.
Set `COMPOSE_PROJECT_NAME` if the Compose project is not named
`geocontextualize`.

A local archive is not enough. Copy the newest archive off the droplet (DigitalOcean
Spaces, another host, or an encrypted laptop) on the same schedule. If the disk
dies, the original and the local copy go together.

Suggested schedule (systemd timer or cron), with offsite copy after it:

```bash
# example: daily at 03:15 UTC
15 3 * * * cd /srv/geocontextualize && /usr/bin/sudo /srv/geocontextualize/deploy/backup.sh /srv/backups/geocontextualize
# then run your approved offsite copy (Spaces/rclone/another host) after the backup
```

Use a dedicated backup user/role where possible, and restrict the backup directory
to root/backup group. Encrypt offsite copies if they leave the host.

## Restore drill (run weekly, and before relying on any new backup)

```bash
cd /srv/geocontextualize
sudo deploy/restore_drill.sh
```

The script:

1. picks the newest `state-*.tar.gz` (or takes an archive path),
2. extracts it to a temporary directory,
3. checks that `usage/workspace.json` exists and parses as a JSON object,
4. prints organisation/user/project/API-key counts and rainfall-cache file count,
5. removes the temporary directory.

It does not touch production. A pass means the archive is readable and the
workspace is recoverable; it does not prove a full container rollback, so also
test the actual restore path in staging/offline before a real incident.

## Full restore procedure (maintenance window)

1. **Notify** and confirm the current backup is recent; run a fresh backup if possible.
2. **Stop writes**: stop the worker and backend (`docker compose stop worker backend`), leave the frontend/nginx up only if needed for read-only checks.
3. **Capture the broken state** to a new archive before overwriting anything:
   `sudo deploy/backup.sh /srv/backups/pre-restore-$(date -u +%Y%m%dT%H%M%SZ)`.
4. **Restore the volumes**. Back up volume names first; the exact command depends on whether you restore into the existing volumes or a fresh project. A safe pattern is to move the old volumes aside and restore the archive into new volumes, then point the Compose project at them. Do not delete the old volumes until the new one is verified.
5. **Start** the backend/worker and run health checks:
   `docker compose up -d`, then `curl --fail http://127.0.0.1:8001/health`.
6. **Verify data**: log in, list a known project/site, confirm API keys/sessions, and check a tile/analysis path that uses the restored cache. Run `deploy/restore_drill.sh` against the new archive.
7. **Watch** logs/errors for 30–60 minutes. Keep the pre-restore archive and old volumes available until sign-off.
8. **Rollback**: if the new state is not correct, stop, restore the previous volumes/archive, and start again. The pre-restore archive is your rollback point.

## Restore from an archive outside Docker

If volumes are unavailable, extract the archive and inspect `usage/workspace.json`
and `rainfall-cache/` in a throwaway directory. Use the extracted files to
rebuild volumes or migrate to the new storage; do not edit production JSON while
the stack is running. The workspace store is atomic per save, but it is still a
single-writer file store; stop the backend/worker before restoring.

## Cadence and acceptance

- Daily backup, offsite copy, weekly restore drill, and a full restore rehearsal
  before any major migration or platform change.
- A backup is only a backup after a successful drill. Record the date, archive
  size, workspace counts, and result.
- If a drill fails, treat the backup as untrusted and fix the pipeline before
  adding more schedule entries.