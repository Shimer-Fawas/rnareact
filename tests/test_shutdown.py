"""Auto-shutdown tests. No GCE and no gcloud needed: the metadata fetch and the
subprocess runner are both injectable."""

import pytest

from rnareact.train.shutdown import gce_identity, stop_self, stop_when_done

GCE = {
    "instance/name": "rnareact-a100",
    "instance/zone": "projects/123456789/zones/asia-southeast1-c",
    "project/project-id": "cot-shimer",
}


def fake_fetch(mapping):
    return lambda path: mapping.get(path)


class Result:
    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stderr = stderr


class TestIdentity:
    def test_zone_is_taken_from_the_metadata_path(self):
        identity = gce_identity(fetch=fake_fetch(GCE))
        assert identity == {
            "name": "rnareact-a100",
            "zone": "asia-southeast1-c",
            "project": "cot-shimer",
        }

    def test_off_gce_returns_none(self):
        assert gce_identity(fetch=fake_fetch({})) is None

    def test_missing_zone_returns_none(self):
        """Stopping without a zone would target the wrong instance."""
        assert gce_identity(fetch=fake_fetch({"instance/name": "box"})) is None


class TestStopSelf:
    def test_builds_the_right_command(self):
        calls = []
        outcome = stop_self(fetch=fake_fetch(GCE),
                            runner=lambda cmd: (calls.append(cmd), Result())[1])
        assert outcome["stopped"] is True
        cmd = calls[0]
        assert cmd[1:5] == ["compute", "instances", "stop", "rnareact-a100"]
        assert "--zone=asia-southeast1-c" in cmd
        assert "--project=cot-shimer" in cmd
        assert "--quiet" in cmd

    def test_stops_rather_than_deletes(self):
        """Delete would discard the weights and checkpoints on the boot disk."""
        calls = []
        stop_self(fetch=fake_fetch(GCE),
                  runner=lambda cmd: (calls.append(cmd), Result())[1])
        assert "delete" not in calls[0]

    def test_off_gce_is_a_no_op(self):
        called = []
        outcome = stop_self(fetch=fake_fetch({}),
                            runner=lambda cmd: called.append(cmd))
        assert outcome == {"stopped": False, "why": "not running on GCE"}
        assert not called

    def test_dry_run_does_not_execute(self):
        called = []
        outcome = stop_self(fetch=fake_fetch(GCE), dry_run=True,
                            runner=lambda cmd: called.append(cmd))
        assert outcome["stopped"] is False and outcome["why"] == "dry run"
        assert not called

    def test_a_failed_stop_is_reported_not_raised(self):
        """A shutdown failure must not mask the training result."""
        outcome = stop_self(
            fetch=fake_fetch(GCE),
            runner=lambda cmd: Result(returncode=1, stderr="PERMISSION_DENIED"),
        )
        assert outcome["stopped"] is False
        assert "PERMISSION_DENIED" in outcome["why"]

    def test_an_exception_in_the_runner_is_swallowed(self):
        def explode(cmd):
            raise TimeoutError("gcloud hung")

        outcome = stop_self(fetch=fake_fetch(GCE), runner=explode)
        assert outcome["stopped"] is False
        assert "TimeoutError" in outcome["why"]


class TestStopWhenDone:
    def test_enabled_stops(self, capsys):
        outcome = stop_when_done(True, fetch=fake_fetch(GCE),
                                 runner=lambda cmd: Result())
        assert outcome["stopped"] is True
        assert "stopping rnareact-a100" in capsys.readouterr().out

    def test_disabled_keeps_the_instance_up(self):
        called = []
        outcome = stop_when_done(False, fetch=fake_fetch(GCE),
                                 runner=lambda cmd: called.append(cmd))
        assert outcome["stopped"] is False
        assert not called

    def test_reports_when_it_could_not_stop(self, capsys):
        stop_when_done(True, fetch=fake_fetch({}), runner=lambda cmd: Result())
        assert "left running" in capsys.readouterr().out
