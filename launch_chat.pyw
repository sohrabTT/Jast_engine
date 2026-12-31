"""Launch C299 Chat: local LFM3 server + clean desktop window."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "data"
LOG_DIR = APP_DIR / "logs"
PROFILE_DIR = APP_DIR / "browser-profile"
LOG_FILE = LOG_DIR / "app.log"
RUNTIME_PYTHONW = ROOT / "runtime" / "python" / "pythonw.exe"
BASE_PORT = 8765
PORT_TRIES = 24
SERVER_PATH = "/api/status"


def _configure_storage() -> None:
    storage = {
        "TEMP": APP_DIR / "temp",
        "TMP": APP_DIR / "temp",
        "TMPDIR": APP_DIR / "temp",
        "NUMBA_CACHE_DIR": APP_DIR / "numba-cache",
        "XDG_CACHE_HOME": APP_DIR / "cache",
        "PIP_CACHE_DIR": APP_DIR / "pip-cache",
        "HF_HOME": APP_DIR / "hf-cache",
        "MPLCONFIGDIR": APP_DIR / "mpl-cache",
    }
    for key, path in storage.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def _maybe_reexec_on_d_runtime() -> None:
    if os.name != "nt" or os.environ.get("C299_REEXEC") == "1":
        return
    bundled = RUNTIME_PYTHONW
    if not bundled.is_file():
        return
    try:
        current = Path(sys.executable).resolve()
        target = bundled.resolve()
    except OSError:
        return
    if current == target:
        return
    env = os.environ.copy()
    env["C299_REEXEC"] = "1"
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [str(target), "-s", str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
        close_fds=True,
        creationflags=flags,
    )
    raise SystemExit(0)


def _redirect_streams() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 2_500_000:
        old = LOG_FILE.with_suffix(".old.log")
        try:
            if old.exists():
                old.unlink()
            LOG_FILE.rename(old)
        except OSError:
            pass
    if sys.stdout is None:
        sys.stdout = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = open(LOG_FILE, "a", encoding="utf-8", buffering=1)


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8")],
        force=True,
    )


def _message_box(text: str, error: bool = True) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, "C299 Chat", 0x10 if error else 0x40)
    except Exception:
        pass


def _get_json(url: str, timeout: float = 0.6) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _find_existing() -> int | None:
    for port in range(BASE_PORT, BASE_PORT + PORT_TRIES):
        data = _get_json(f"http://127.0.0.1:{port}{SERVER_PATH}")
        if data and data.get("app") == "c299-chat":
            return port
    return None


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _choose_port(host: str = "127.0.0.1") -> int:
    for port in range(BASE_PORT, BASE_PORT + PORT_TRIES):
        if _port_free(port, host):
            return port
    raise RuntimeError("No free local port found for C299 Chat")


def _connect_host(host: str) -> str:
    return "127.0.0.1" if host in ("", "0.0.0.0", "::", None) else host


def _browser_candidates() -> list[Path]:
    local = os.environ.get("LOCALAPPDATA", "")
    pf = os.environ.get("PROGRAMFILES", r"C:\Program Files")
    pf86 = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    paths = [
        Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    return [p for p in paths if p.is_file()]


def _open_window(port: int, host: str = "127.0.0.1") -> None:
    url = f"http://{_connect_host(host)}:{port}/"
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    for exe in _browser_candidates():
        try:
            args = [
                str(exe),
                f"--app={url}",
                "--window-size=1120,840",
                f"--user-data-dir={PROFILE_DIR}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-sync",
                "--disable-features=msEdgeFirstRunExperience",
            ]
            subprocess.Popen(
                args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                close_fds=True,
            )
            return
        except Exception:
            continue
    webbrowser.open(url, new=2)


def _wait_until_live(port: int, timeout: float = 12.0, host: str = "127.0.0.1") -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = _get_json(f"http://{_connect_host(host)}:{port}{SERVER_PATH}", timeout=0.5)
        if data and data.get("app") == "c299-chat":
            return True
        time.sleep(0.15)
    return False


def main() -> int:
    _maybe_reexec_on_d_runtime()
    _configure_storage()
    parser = argparse.ArgumentParser(description="C299 Chat launcher")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--host", default=os.environ.get("C299_HOST", "127.0.0.1"),
                        help="Bind address (use 0.0.0.0 to allow trusted LAN/mobile access)")
    args = parser.parse_args()
    bind_host = args.host

    _redirect_streams()
    _setup_logging()
    sys.path.insert(0, str(ROOT / "src"))
    logging.getLogger("jast").info("launcher start (root=%s)", ROOT)

    if not args.no_browser and args.port is None:
        existing = _find_existing()
        if existing is not None:
            logging.getLogger("jast").info("existing C299 Chat server on port %d", existing)
            _open_window(existing)
            return 0

    port = args.port or _choose_port(bind_host)
    start_error: list[str] = []
    ready_event = threading.Event()

    def run() -> None:
        try:
            from jast.chat_server import run_server

            ready_event.set()
            run_server(port=port, model_path=Path(args.model) if args.model else None, host=bind_host)
        except Exception as exc:  # pragma: no cover - UI fallback
            start_error.append(f"{type(exc).__name__}: {exc}")
            logging.getLogger("jast").exception("server failed to start")
            ready_event.set()

    thread = threading.Thread(target=run, name="c299-server", daemon=False)
    thread.start()
    ready_event.wait(10.0)

    if start_error:
        _message_box("راه‌اندازی C299 Chat ناموفق بود:\n\n" + start_error[0])
        return 1

    if not _wait_until_live(port, host=bind_host):
        msg = start_error[0] if start_error else "سرور محلی پاسخ نداد. جزئیات در فایل log آمده است:\n" + str(LOG_FILE)
        _message_box("راه‌اندازی C299 Chat ناموفق بود:\n\n" + msg)
        return 1

    if not args.no_browser:
        _open_window(port, bind_host)

    while thread.is_alive():
        thread.join(0.5)
        if start_error:
            break
    return 0 if not start_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
