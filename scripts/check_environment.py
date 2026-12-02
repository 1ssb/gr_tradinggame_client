"""Validate this checkout offline, including both client serialization paths.

This checks execution compatibility and synthetic callback speed. It does not
evaluate strategy quality, reproduce the remote server, or submit to a server.
"""

from __future__ import annotations

import argparse
import atexit
import ast
import base64
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import platform
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch


REPOSITORY = Path(__file__).resolve().parents[1]
PARAMETERS = ("reward", "lockout", "t", "T", "your_score", "other_scores", "is_locked")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def audit_imports(source: str) -> dict:
    tree = ast.parse(source, filename="solution.py")
    allowed = sys.stdlib_module_names | {"numpy", "pandas", "__future__"}
    imports = set()
    dynamic_imports = set()
    dynamic_aliases = {"__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            require(node.level == 0, "Relative imports are unavailable in the submitted standalone source")
            imports.add((node.module or "").split(".")[0])
            if node.module in {"importlib", "builtins"}:
                dynamic_aliases.update(alias.asname or alias.name for alias in node.names if alias.name in {"import_module", "__import__"})
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        recognizable = (
            isinstance(node.func, ast.Name) and node.func.id in dynamic_aliases
            or isinstance(node.func, ast.Attribute) and node.func.attr in {"import_module", "__import__"}
        )
        if recognizable:
            require(bool(node.args) and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str),
                    "A dynamic import cannot be audited because its module name is not a string literal")
            dynamic_imports.add(node.args[0].value.split(".")[0])
    forbidden = (imports | dynamic_imports) - allowed
    require(not forbidden, f"Strategy imports unavailable on the documented server: {', '.join(sorted(forbidden))}")
    return {
        "imports": sorted(imports), "recognizable_dynamic_imports": sorted(dynamic_imports),
        "permitted_third_party_roots": ["numpy", "pandas"],
        "scope": "AST import statements and recognizable dynamic import calls; this is not a sandbox",
    }


def check_signature(play) -> dict:
    signature = inspect.signature(play)
    require(tuple(signature.parameters) == PARAMETERS, "play must have exactly the seven documented parameters in their documented order")
    require(all(parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD for parameter in signature.parameters.values()),
            "play parameters must accept the documented positional arguments")
    require(all(parameter.default is inspect.Parameter.empty for parameter in signature.parameters.values()),
            "play must implement the exact signature without default arguments")
    return {"parameters": list(PARAMETERS), "signature": str(signature)}


def deny_network(*args, **kwargs):
    raise AssertionError("Live HTTP is disabled by this offline environment check")


def check_state_wrappers(Blackbox, Plackbox, cloudpickle) -> dict:
    # This deliberately trivial probe tests the adapters, not a game strategy.
    source = (
        "history = []\n"
        "def play(reward, lockout, t, T, your_score, other_scores, is_locked):\n"
        "    history.append(reward)\n"
        "    return len(history) % 2 == 0\n"
    )
    first = Blackbox(source)
    second = Blackbox(source)
    args = (1.0, 15, 1, 2000, 0.0, [], False)
    require([first(*args), first(*args), first(*args)] == [False, True, False], "Source wrapper did not retain state")
    require(second(*args) is False, "Fresh source wrappers unexpectedly share probe state")
    namespace = {}
    exec(compile(source, "<offline-state-probe>", "exec"), namespace)
    callable_wrapper = Plackbox(cloudpickle.dumps(namespace["play"]))
    require([callable_wrapper(*args), callable_wrapper(*args), callable_wrapper(*args)] == [False, True, False], "Callable wrapper did not retain state")
    return {
        "source_state_persists_across_calls": True,
        "fresh_source_probe_namespaces_are_independent": True,
        "callable_state_persists_across_calls": True,
        "server_game_lifecycle": "not established by this client-only check",
    }


def benchmark_source(source: str, generate_function, np) -> dict:
    encoded = "s" + base64.b64encode(source.encode("utf-8")).decode("ascii")
    wrapped = generate_function(encoded)
    call_seconds = 0.0
    score = 0.0
    locked_until = 0
    locked_calls = 0
    started = time.perf_counter()
    for t in range(1, 2001):
        # A reproducible input trace; no claims about the real reward law,
        # opponent behavior, or rules for sharing rewards follow from it.
        reward = float((t * 137) % 1000) / 10.0
        other_scores = [] if t == 1 else [(float((index + 1) * t) / 23.0, (index + t) % 19 < 4) for index in range(23)]
        is_locked = t <= locked_until
        locked_calls += int(is_locked)
        tick = time.perf_counter()
        answer = wrapped(reward, 15, t, 2000, score, other_scores, is_locked)
        call_seconds += time.perf_counter() - tick
        require(isinstance(answer, (bool, np.bool_)), "Source callback returned a value other than bool/numpy.bool_")
        if answer and not is_locked:
            score += reward
            locked_until = t + 15
    elapsed = time.perf_counter() - started
    average = call_seconds / 2000
    require(average < 0.015, f"Source callback averaged {average * 1000:.3f} ms, exceeding the local 15 ms target")
    return {
        "path": "generate_function(source_base64)", "calls": 2000, "T": 2000,
        "lockout": 15, "other_teams_after_round_one": 23,
        "locked_calls_exercised": locked_calls,
        "callback_seconds": call_seconds, "callback_mean_ms": average * 1000,
        "wall_seconds_including_input_generation": elapsed,
        "local_target_mean_ms": 15.0,
        "interpretation": "Synthetic execution-speed smoke check, not strategy performance or a remote-server timing guarantee",
    }


@contextmanager
def repository_directory():
    original = Path.cwd()
    os.chdir(REPOSITORY)
    try:
        yield
    finally:
        os.chdir(original)


def check_mock_submission(source: str, generate_function, np) -> dict:
    config = types.ModuleType("config")
    config.TEAM_NAME = "offline-environment-check"
    config.PASSWORD = "offline-only-placeholder"
    config.SERVER = "http://offline.invalid:5000"
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            return None

    def fake_post(url, **kwargs):
        require(url == "http://offline.invalid:5000/receive", "submit.py did not use the expected /receive route")
        payload = kwargs.get("json", {})
        require(set(payload) == {"team", "password", "time", "submission"}, "Unexpected submission JSON fields")
        require(payload["team"] == config.TEAM_NAME and payload["password"] == config.PASSWORD, "Synthetic config was not used")
        expected = "s" + base64.b64encode(source.encode("utf-8")).decode("ascii")
        require(payload["submission"] == expected, "submit.py did not send the exact source-string payload")
        decoded = base64.b64decode(payload["submission"][1:], validate=True).decode("utf-8")
        require(decoded == source, "Source payload did not round-trip exactly")
        callable_from_payload = generate_function(payload["submission"])
        answer = callable_from_payload(1.0, 15, 1, 2000, 0.0, [], False)
        require(isinstance(answer, (bool, np.bool_)), "Decoded mocked submission was not callable with the documented signature")
        calls.append(True)
        return FakeResponse()

    # Captured output includes the client's normal success text. Do not show it
    # to a user, because this is explicitly a mocked, offline submission.
    with patch.dict(sys.modules, {"config": config}), patch("requests.post", side_effect=fake_post), repository_directory():
        runpy.run_path(str(REPOSITORY / "submit.py"), run_name="__main__")
    require(len(calls) == 1, "Expected exactly one mocked HTTP request")
    return {
        "mode": "offline mocked transport; no server contacted", "mock_request_count": len(calls),
        "route": "/receive", "payload_prefix": "s", "exact_source_roundtrip": True,
        "real_config_imported": False, "success_messages_suppressed": True,
    }


def environment_details() -> dict:
    installed = sorted(
        ({"name": distribution.metadata["Name"], "version": distribution.version} for distribution in metadata.distributions()),
        key=lambda item: item["name"].lower(),
    )
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True, timeout=10)
    lock = REPOSITORY / "uv.lock"
    return {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "git_sha": git.stdout.strip() if git.returncode == 0 else None,
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "installed_distributions": installed,
    }


def execute(report: dict) -> None:
    require(sys.version_info >= (3, 11), "Use Python 3.11 or newer as documented in the repository README")
    # This repository includes tracked bytecode. The validator should not
    # modify generated files while importing the official client and solution.
    sys.dont_write_bytecode = True
    source = (REPOSITORY / "solution.py").read_text(encoding="utf-8")
    report["solution_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    report["import_audit"] = audit_imports(source)
    sys.path.insert(0, str(REPOSITORY))
    from gr_tradinggame.coding.blackbox import Blackbox, Plackbox, generate_function
    from gr_tradinggame.coding.client import Client
    import cloudpickle
    import numpy as np
    play = importlib.import_module("solution").play
    report["signature"] = check_signature(play)
    client = Client("offline-environment-check", password="offline-only-placeholder")
    with patch("requests.post", side_effect=deny_network), patch("requests.sessions.Session.request", side_effect=deny_network):
        report["state_adapters"] = check_state_wrappers(Blackbox, Plackbox, cloudpickle)
        for label, candidate in (("callable_cloudpickle", play), ("source_blackbox", source)):
            random.seed(20261202)
            tick = time.perf_counter()
            client.test(candidate)
            report.setdefault("official_client_tests", {})[label] = {
                "passed": True, "elapsed_seconds": time.perf_counter() - tick,
                "game_like_calls": 300, "game_like_T_argument": 2000,
                "random_cases": 1000, "fixed_case_calls": 12,
            }
        report["full_round_timing"] = benchmark_source(source, generate_function, np)
        random.seed(20261202)
        report["mock_submission"] = check_mock_submission(source, generate_function, np)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPOSITORY / "artifacts" / "environment.json")
    args = parser.parse_args()
    report = {
        "mode": "offline environment validation; no live submission",
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "error",
        "environment": environment_details(),
    }
    stdout, stderr = io.StringIO(), io.StringIO()
    started = time.perf_counter()
    original_ipython_dir = os.environ.get("IPYTHONDIR")
    # Register cleanup before IPython registers its shell shutdown callbacks.
    # Their SQLite histories must remain available until those callbacks run.
    directory = tempfile.mkdtemp(prefix="gr-offline-ipython-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    try:
        os.environ["IPYTHONDIR"] = directory
        with redirect_stdout(stdout), redirect_stderr(stderr):
            execute(report)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if original_ipython_dir is None:
            os.environ.pop("IPYTHONDIR", None)
        else:
            os.environ["IPYTHONDIR"] = original_ipython_dir
    report["elapsed_seconds"] = time.perf_counter() - started
    report["captured_output_lines_suppressed"] = len(stdout.getvalue().splitlines()) + len(stderr.getvalue().splitlines())
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=".environment-", suffix=".json", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output)
    print(json.dumps({
        "mode": "OFFLINE ONLY", "status": report["status"], "report": str(output),
        "elapsed_seconds": round(report["elapsed_seconds"], 3),
    }))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
