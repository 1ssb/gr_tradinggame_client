TEAM_NAME = ""
PASSWORD = ""
SERVER = "ec2-54-217-141-255.eu-west-1.compute.amazonaws.com:5000"

# Keep shared source defaults empty; load this machine's ignored credentials.
import json as _json
from pathlib import Path as _Path

_local_path = _Path(__file__).with_name("config.local.json")
if _local_path.is_file():
    _local = _json.loads(_local_path.read_text(encoding="utf-8"))
    if not isinstance(_local, dict):
        raise ValueError("config.local.json must contain a JSON object")
    for _name in ("TEAM_NAME", "PASSWORD", "SERVER"):
        if _name in _local:
            if not isinstance(_local[_name], str):
                raise ValueError(f"config.local.json field {_name} must be a string")
            globals()[_name] = _local[_name]
