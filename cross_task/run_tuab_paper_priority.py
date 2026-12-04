"""Public dependency subset: function bodies copied from the project helper.
Only functions needed by the included replacement study are distributed.
The historical study still requires separate authorized data and provenance.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
EXPECTED_GPU = "ORIGINAL_AUTHORIZED_GPU_NOT_DISTRIBUTED"

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_sources(repo, study, protocol, expected_hash):
    canonical = hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if canonical != expected_hash:
        raise ValueError("Original training protocol identity differs")
    settings = protocol["shared_settings"]
    if (settings["epochs"] != 50 or settings["stop_after_epoch"] != 50
            or settings["seed"] != 0 or settings["skip_final_test"] is not True):
        raise ValueError("Expected original seed-0 50/50 validation-only training")
    for name, expected in protocol["code_sha256"].items():
        if digest(repo / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    if digest(protocol["pretrained"]) != protocol["pretrained_sha256"]:
        raise ValueError("Pretrained weights changed")
    if digest(Path(protocol["data_root"]) / "tuab_manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Dataset manifest changed")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout.strip().splitlines()
    if gpu != [EXPECTED_GPU]:
        raise ValueError("This controller requires the original single A6000 GPU")

