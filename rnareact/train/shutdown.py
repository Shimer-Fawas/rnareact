"""Stop the GCE instance when a run finishes, so A100s stop billing.

Four A100s bill for every second the instance is RUNNING, whether or not
anything is on the GPUs, so a run that finishes overnight and leaves the box up
costs more than the run did. train.py calls stop_when_done() from a finally
block, so it fires on a crash as well as on success.

The instance identifies itself from the GCE metadata server rather than taking
its name from a flag: a flag can be copied between runs and then stops the
wrong box. Off GCE the metadata server is unreachable and every function here
becomes a no-op, so the same code runs unchanged on a laptop.
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request

METADATA_ROOT = "http://metadata.google.internal/computeMetadata/v1"
METADATA_HEADERS = {"Metadata-Flavor": "Google"}


def _fetch(path: str, timeout: float) -> str | None:
    request = urllib.request.Request(f"{METADATA_ROOT}/{path}", headers=METADATA_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode().strip()
    except (urllib.error.URLError, OSError, ValueError):
        return None


def gce_identity(*, timeout: float = 1.0, fetch=None) -> dict[str, str] | None:
    """Return {name, zone, project} when running on GCE, else None.

    The timeout is short on purpose: off GCE the hostname does not resolve and
    we want a fast no-op, not a stalled shutdown path.
    """
    fetch = fetch or (lambda p: _fetch(p, timeout))
    name = fetch("instance/name")
    if not name:
        return None
    zone = fetch("instance/zone") or ""
    # The metadata server returns "projects/123456/zones/asia-southeast1-c".
    zone = zone.rsplit("/", 1)[-1]
    project = fetch("project/project-id") or ""
    if not zone:
        return None
    return {"name": name, "zone": zone, "project": project}


def stop_self(
    *,
    reason: str = "run finished",
    dry_run: bool = False,
    timeout: float = 1.0,
    fetch=None,
    runner=None,
) -> dict:
    """Stop the instance this process is running on.

    Returns a dict describing what happened; never raises, because a failure to
    shut down must not mask the training result that preceded it. 'stop' rather
    than 'delete' keeps the boot disk, the weights and the checkpoints.
    """
    identity = gce_identity(timeout=timeout, fetch=fetch)
    if identity is None:
        return {"stopped": False, "why": "not running on GCE"}

    gcloud = shutil.which("gcloud")
    if gcloud is None and runner is None:
        return {"stopped": False, "why": "gcloud not on PATH", **identity}

    command = [
        gcloud or "gcloud", "compute", "instances", "stop", identity["name"],
        f"--zone={identity['zone']}", "--quiet",
    ]
    if identity.get("project"):
        command.append(f"--project={identity['project']}")

    if dry_run:
        return {"stopped": False, "why": "dry run", "command": command, **identity}

    run = runner or (
        lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    )
    try:
        result = run(command)
    except Exception as exc:  # noqa: BLE001 - must not mask the training result
        return {"stopped": False, "why": f"{type(exc).__name__}: {exc}", **identity}

    ok = getattr(result, "returncode", 1) == 0
    return {
        "stopped": ok,
        "why": reason if ok else (getattr(result, "stderr", "") or "").strip()[:300],
        "command": command,
        **identity,
    }


def stop_when_done(enabled: bool = True, *, reason: str = "run finished", **kwargs) -> dict:
    """Entry point for train.py's finally block.

    Call with enabled=False to keep the instance up (for an interactive session
    where another run follows).
    """
    if not enabled:
        return {"stopped": False, "why": "disabled by --no-stop-when-done"}
    outcome = stop_self(reason=reason, **kwargs)
    if outcome["stopped"]:
        print(f"[shutdown] stopping {outcome['name']} in {outcome['zone']}: {reason}",
              flush=True)
    else:
        print(f"[shutdown] instance left running: {outcome['why']}", flush=True)
    return outcome
