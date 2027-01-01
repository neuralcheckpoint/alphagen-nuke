"""Control the configured local ComfyUI: with its installed CLI, or on Windows directly."""

import json
import os
import shutil
import subprocess
import time
from urllib.error import HTTPError

from aitools_engine.events import emit
from aitools_engine.i18n import tr
from . import pipeline, subject

# comfy-cli launches ComfyUI with its own environment, not the portable build's
# python_embeded, so on Windows ComfyUI is started and stopped here.
WINDOWS = os.name == "nt"
LOG = os.path.join("user", "alphagen-backend.log")  # under the ComfyUI root


def online(config):
    try:
        stats = pipeline._request(config, "/system_stats", timeout=2)
    except HTTPError:
        raise RuntimeError(tr("The backend port is occupied by an unexpected HTTP service"))
    except OSError:
        return False
    if not isinstance(stats, dict) or "system" not in stats or "devices" not in stats:
        raise RuntimeError(tr("The backend port is occupied by an unexpected HTTP service"))
    return True


def _server_env():
    """The engine's environment without its venv, so ComfyUI's Python sees only its own packages."""
    env = dict(os.environ)
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    # Its output goes to a log file, where Windows would use cp1252: a custom node that
    # prints an emoji while loading kills ComfyUI before it listens.
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _launch(config):
    """Start ComfyUI detached from this engine. Nuke reads the engine's output until the
    pipe closes, so the server must not inherit it, and it must outlive the engine."""
    python = subject.comfy_python(config["root"])
    if python is None:
        raise RuntimeError(tr("ComfyUI's Python environment not found next to {}", config["root"]))
    log_path = os.path.join(config["root"], LOG)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    command = [python, "main.py", "--listen", config["host"], "--port", str(config["port"]), "--vram-headroom", "1"]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    with open(log_path, "ab") as log:
        options = dict(cwd=config["root"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                       env=_server_env(), close_fds=True)
        try:
            # Out of any job object Nuke runs in, so closing Nuke leaves the server up.
            return subprocess.Popen(command, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options)
        except OSError:
            return subprocess.Popen(command, creationflags=flags, **options)


def _listener(port):
    """(pid, command line) of the process listening on ``port``, or None."""
    script = ("$c = Get-NetTCPConnection -LocalPort {} -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1;"
              "if ($c) {{ $p = Get-CimInstance Win32_Process -Filter \"ProcessId=$($c.OwningProcess)\";"
              "@{{pid = [int]$c.OwningProcess; command = [string]$p.CommandLine}} | ConvertTo-Json -Compress }}"
              ).format(int(port))
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, text=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    output = result.stdout.strip()
    if not output:
        return None
    found = json.loads(output)
    return found["pid"], found["command"]


def _terminate(config):
    found = _listener(config["port"])
    if found is None:
        return
    pid, command = found
    if "main.py" not in command:
        raise RuntimeError(tr("The process on port {} is not ComfyUI; stop it yourself: {}", config["port"], command))
    result = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, timeout=60,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-3000:])


def _comfy_cli(action, config):
    cli = shutil.which("comfy")
    if cli is None:
        raise RuntimeError(tr("Install comfy-cli to control the backend from Nuke"))
    if action == "stop":
        command = [cli, "--workspace", config["root"], "stop", "--port", str(config["port"])]
    else:
        command = [cli, "--workspace", config["root"], "launch", "--background", "--",
                   "--listen", config["host"], "--port", str(config["port"]), "--vram-headroom", "1"]
    environment = os.environ.copy()
    environment["PATH"] = os.path.dirname(cli) + os.pathsep + environment.get("PATH", "")
    result = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()[-3000:])


def _log_tail(config):
    try:
        with open(os.path.join(config["root"], LOG), "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()[-3000:].strip()
    except OSError:
        return ""


def control(action, *, config=None, progress=None):
    config = config or pipeline._runtime()
    active = online(config)
    if action not in ("start", "stop", "status"):
        raise ValueError("Unknown backend action")
    if action == "status" or active == (action == "start"):
        emit(progress, "backend", message=tr("backend online" if active else "backend offline"))
        return 0
    if action == "stop":
        pipeline._require_comfy_idle(config)
    emit(progress, "status", message=tr("starting backend..." if action == "start" else "stopping backend..."), percent=0)
    process = None
    if not WINDOWS:
        _comfy_cli(action, config)
    elif action == "start":
        process = _launch(config)
    else:
        _terminate(config)
    # A first start loads every custom node; give a launch of our own longer.
    deadline = time.monotonic() + (300 if process is not None else 120)
    while online(config) != (action == "start"):
        if process is not None and process.poll() is not None:
            raise RuntimeError(tr("ComfyUI exited while starting:\n{}", _log_tail(config)))
        if time.monotonic() >= deadline:
            raise RuntimeError(tr("Backend did not reach the requested state; check comfy logs"))
        time.sleep(0.5)
    emit(progress, "backend", message=tr("backend online" if action == "start" else "backend offline"))
    return 0
