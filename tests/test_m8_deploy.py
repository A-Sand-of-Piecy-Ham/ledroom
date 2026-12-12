"""M8: the systemd unit and the deploy script. Checked as files; the Pi run is Checkpoint B."""

import configparser
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNIT = ROOT / "deploy" / "ledroom.service"
DEPLOY = ROOT / "scripts" / "deploy-pi"


def unit() -> configparser.ConfigParser:
    # strict=False: a unit file may repeat a key (two ExecStartPre lines).
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str  # keys are case-sensitive
    cp.read(UNIT)
    return cp


def test_unit_runs_the_app():
    svc = unit()["Service"]
    words = svc["ExecStart"].split()
    assert "ledroom" in words[0] and "run" in words[1:]
    assert words[0].startswith("/"), "systemd needs an absolute ExecStart path"


def test_unit_restarts_on_failure():
    assert unit()["Service"]["Restart"] == "on-failure"


def test_unit_runs_as_the_pi_user_with_audio_access():
    svc = unit()["Service"]
    assert svc["User"] == "user"
    assert "audio" in svc["SupplementaryGroups"].split()


def test_unit_waits_for_the_network_and_starts_at_boot():
    cp = unit()
    assert "network-online.target" in cp["Unit"]["After"]
    assert "multi-user.target" in cp["Install"]["WantedBy"]


def test_unit_has_a_working_directory_with_the_config():
    svc = unit()["Service"]
    assert svc["WorkingDirectory"].startswith("/")  # config/room.toml is relative to it


def test_deploy_script_is_executable_bash_that_parses():
    assert DEPLOY.is_file() and os.access(DEPLOY, os.X_OK)
    assert DEPLOY.read_text().startswith("#!") and "bash" in DEPLOY.read_text().splitlines()[0]
    r = subprocess.run(["bash", "-n", str(DEPLOY)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_deploy_script_stops_on_errors_and_restarts_the_service():
    text = DEPLOY.read_text()
    assert "set -e" in text
    assert "systemctl" in text and "ledroom" in text and "restart" in text


def test_readme_has_a_deploy_section():
    readme = (ROOT / "README.md").read_text()
    heads = [line for line in readme.splitlines() if line.startswith("#")]
    assert any("deploy" in h.lower() for h in heads)
