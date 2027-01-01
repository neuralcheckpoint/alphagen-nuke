import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parent / "aitools"))
sys.path.insert(0, str(PROJECT_ROOT))

from alphagen import backend  # noqa: E402


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(backend, "WINDOWS", False)  # comfy-cli; Windows has its own tests below
    return {"root": "/comfy", "host": "127.0.0.1", "port": 8191}


def test_start_reuses_online_backend(monkeypatch, config):
    monkeypatch.setattr(backend, "online", lambda _config: True)
    run = MagicMock()
    monkeypatch.setattr(backend.subprocess, "run", run)
    assert backend.control("start", config=config) == 0
    run.assert_not_called()


def test_stop_refuses_busy_queue(monkeypatch, config):
    monkeypatch.setattr(backend, "online", lambda _config: True)
    monkeypatch.setattr(backend.shutil, "which", lambda _name: "/bin/comfy")
    monkeypatch.setattr(backend.pipeline, "_request", lambda *_args, **_kwargs: {"queue_running": [1], "queue_pending": []})
    run = MagicMock()
    monkeypatch.setattr(backend.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="busy"):
        backend.control("stop", config=config)
    run.assert_not_called()


@pytest.mark.parametrize("action,states", [("start", [False, True]), ("stop", [True, False])])
def test_control_checks_requested_state(monkeypatch, config, action, states):
    monkeypatch.setattr(backend, "online", MagicMock(side_effect=states))
    monkeypatch.setattr(backend.shutil, "which", lambda _name: "/bin/comfy")
    monkeypatch.setattr(backend.pipeline, "_require_comfy_idle", lambda _config: None)
    run = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(backend.subprocess, "run", run)
    events = []
    assert backend.control(action, config=config, progress=events.append) == 0
    command = run.call_args.args[0]
    assert command[:3] == ["/bin/comfy", "--workspace", "/comfy"]
    assert "8191" in command
    assert events[-1]["event"] == "backend"


def test_status_rejects_unrelated_http_service(monkeypatch, config):
    monkeypatch.setattr(backend.pipeline, "_request", lambda *_args, **_kwargs: {"ok": True})
    with pytest.raises(RuntimeError, match="unexpected HTTP"):
        backend.online(config)


def test_status_rejects_http_error_instead_of_calling_it_offline(monkeypatch, config):
    def request(*_args, **_kwargs):
        raise HTTPError("http://localhost", 404, "missing", None, None)
    monkeypatch.setattr(backend.pipeline, "_request", request)
    with pytest.raises(RuntimeError, match="unexpected HTTP"):
        backend.online(config)


def test_windows_start_runs_comfyui_python_detached_with_a_log(monkeypatch, config, tmp_path):
    monkeypatch.setattr(backend, "WINDOWS", True)
    config["root"] = str(tmp_path)
    monkeypatch.setattr(backend, "online", MagicMock(side_effect=[False, False, True]))
    monkeypatch.setattr(backend.subject, "comfy_python", lambda _root: "python_embeded/python.exe")
    monkeypatch.setattr(backend.time, "sleep", lambda _seconds: None)
    for name in ("CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW", "CREATE_BREAKAWAY_FROM_JOB"):
        monkeypatch.setattr(backend.subprocess, name, 1, raising=False)
    popen = MagicMock(return_value=SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(backend.subprocess, "Popen", popen)

    assert backend.control("start", config=config) == 0
    command, options = popen.call_args.args[0], popen.call_args.kwargs
    assert command[:2] == ["python_embeded/python.exe", "main.py"] and "8191" in command
    assert options["cwd"] == str(tmp_path) and options["stdin"] == backend.subprocess.DEVNULL
    assert options["stdout"] is not backend.subprocess.PIPE  # never Nuke's pipe
    assert (tmp_path / backend.LOG).is_file()


def test_windows_start_reports_comfyui_dying(monkeypatch, config, tmp_path):
    monkeypatch.setattr(backend, "WINDOWS", True)
    config["root"] = str(tmp_path)
    monkeypatch.setattr(backend, "online", lambda _config: False)
    monkeypatch.setattr(backend.subject, "comfy_python", lambda _root: "python.exe")
    for name in ("CREATE_NEW_PROCESS_GROUP", "CREATE_NO_WINDOW", "CREATE_BREAKAWAY_FROM_JOB"):
        monkeypatch.setattr(backend.subprocess, name, 1, raising=False)

    def popen(_command, stdout, **_options):
        stdout.write(b"ModuleNotFoundError: No module named 'torch'")
        return SimpleNamespace(poll=lambda: 1)

    monkeypatch.setattr(backend.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError, match="torch"):
        backend.control("start", config=config)


@pytest.mark.parametrize("command,killed", [("python.exe main.py --port 8191", True), ("nginx.exe", False)])
def test_windows_stop_kills_only_comfyui_on_the_port(monkeypatch, config, command, killed):
    monkeypatch.setattr(backend, "WINDOWS", True)
    monkeypatch.setattr(backend, "online", MagicMock(side_effect=[True, False]))
    monkeypatch.setattr(backend.pipeline, "_require_comfy_idle", lambda _config: None)
    monkeypatch.setattr(backend, "_listener", lambda port: (4242, command) if port == 8191 else None)
    monkeypatch.setattr(backend.subprocess, "CREATE_NO_WINDOW", 1, raising=False)
    run = MagicMock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(backend.subprocess, "run", run)
    if killed:
        assert backend.control("stop", config=config) == 0
        assert run.call_args.args[0] == ["taskkill", "/PID", "4242", "/T", "/F"]
    else:
        with pytest.raises(RuntimeError, match="not ComfyUI"):
            backend.control("stop", config=config)
        run.assert_not_called()
