"""Public dependency subset: function bodies copied from the project helper.
Only functions needed by the included replacement study are distributed.
The historical study still requires separate authorized data and provenance.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import subprocess
from run_tuab_paper_priority import EXPECTED_GPU, digest, read, utc, write
EXPECTED_PARAMETERS = {"full": 5820137, "lora": 77401}
CHANNELS = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "A1", "A2", "FZ", "CZ", "PZ", "T1", "T2"]

def require(value, message):
    if not value: raise ValueError(message)


def first_max(rows):
    require(len(rows) == 50 and [r.get("epoch") for r in rows] == list(range(50)), "Expected contiguous epochs 0..49")
    for row in rows:
        value = row.get("val_accuracy")
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1, "Invalid selection metric")
    return max(rows, key=lambda r: r["val_accuracy"])


def file_hash(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def inventory(data_root, manifest, split):
    """Align identifiers with exactly the lexically sorted native loader order."""
    files = sorted(p.name for p in (data_root / split).glob("*.pkl") if p.is_file())
    records = [r for r in manifest["files"] if r.get("split") == split and r.get("status") == "processed"]
    prefixes = {r["output_prefix"]: r for r in records}
    require(len(prefixes) == len(records) and sum(r["segments"] for r in records) == len(files), "Record manifest inventory differs")
    patient_map = {p: f"P{i + 1:05d}" for i, p in enumerate(sorted({r['subject'] for r in manifest['files'] if r.get('status') == 'processed'}))}
    windows, per_record = [], {}
    for name in files:
        prefix, suffix = Path(name).stem.rsplit("_", 1)
        require(suffix.isdigit() and prefix in prefixes, "Segment name does not map to the manifest")
        source = prefixes[prefix]; index = int(suffix)
        require(0 <= index < source["segments"] and source["label"] in (0, 1), "Invalid record segment or label")
        per_record.setdefault(prefix, []).append(index)
        windows.append({"filename": name, "patient_id": patient_map[source["subject"]],
                        "recording_id": hashlib.sha256(prefix.encode()).hexdigest(), "segment_index": index,
                        "label": int(source["label"])})
    for prefix, indices in per_record.items():
        require(sorted(indices) == list(range(prefixes[prefix]["segments"])), "Missing/duplicated chronological segments")
    protected = {"split": split, "order": "native lexically sorted filenames; segment_indices provide chronological order",
                 "filenames_sha256": file_hash(files), "windows": windows,
                 "records": [{"output_prefix": p, "patient_source_id": r["subject"], "patient_id": patient_map[r["subject"]],
                              "recording_id": hashlib.sha256(p.encode()).hexdigest(), "label": r["label"], "segments": r["segments"]}
                             for p, r in sorted(prefixes.items())]}
    return files, windows, protected


def check_alignment(dataset, files, windows, data_root, split):
    import numpy as np
    require(dataset.files == files and len(dataset) == len(windows), "Native dataset order differs from metadata")
    probes = sorted({0, len(files) // 2, len(files) - 1})
    for i in probes:
        with (data_root / split / files[i]).open("rb") as stream: original = pickle.load(stream)
        signal, label = dataset[i]
        require(windows[i]["filename"] == files[i] and label == windows[i]["label"] == int(original["y"])
                and np.array_equal(signal.numpy(), np.asarray(original["X"], dtype=np.float32)), "First/middle/last signal-label-ID alignment failed")
    return probes


def verify_model_source(registry_root, row, registry, native, load_model=True):
    from checkpoint_utils import load_checkpoint
    files = row["files"]
    for info in files.values():
        path = (registry_root / info["path"]).resolve()
        require(path.is_relative_to(registry_root) and digest(path) == info["sha256"], "Source file hash differs")
    meta = read(registry_root / files["metadata"]["path"]); summary = read(registry_root / files["summary"]["path"])
    rows = [json.loads(line) for line in (registry_root / files["log"]["path"]).read_text().splitlines() if line.strip()]
    best = first_max(rows); method, seed = row["method"], row["seed"]
    require(method in EXPECTED_PARAMETERS and seed in (0, 1, 2) and all(r.get("n_parameters") == EXPECTED_PARAMETERS[method] for r in rows), "Method/seed/parameter evidence differs")
    require(summary.get("synthetic") is False and summary.get("selection_metric") == "accuracy" and summary.get("seed") == seed
            and summary.get("best_epoch") == best["epoch"] and abs(summary.get("best_validation_metric", -1) - best["val_accuracy"]) < 1e-12, "Summary first-maximum selection differs")
    require(meta.get("synthetic") is False and meta.get("datasets") == registry["dataset_splits"] and meta.get("channels") == CHANNELS
            and meta.get("manifest_sha256", {}).get("tuab_manifest.json") == registry["manifest_sha256"], "Source dataset/channel evidence differs")
    checkpoint = load_checkpoint(registry_root / files["checkpoint"]["path"], trusted=True)
    saved = vars(checkpoint["args"]) if isinstance(checkpoint["args"], argparse.Namespace) else dict(checkpoint["args"])
    require(checkpoint.get("epoch") == best["epoch"] and saved.get("seed") == seed and saved.get("epochs") == 50
            and saved.get("dataset") == "TUAB" and saved.get("nb_classes") == 1
            and saved.get("lora_rank", 0) == (8 if method == "lora" else 0)
            and not saved.get("lora_signal_gate", False) and not saved.get("train_last_blocks", 0)
            and not saved.get("channel_noise_prob", 0), "Checkpoint is not the declared original full/ordinary-LoRA model")
    architecture = ("model", "nb_classes", "drop", "drop_path", "attn_drop_rate", "use_mean_pooling", "init_scale",
                    "rel_pos_bias", "abs_pos_emb", "layer_scale_init_value", "qkv_bias")
    require(all(saved.get(k) == meta["arguments"].get(k) for k in architecture), "Stored model architecture differs from metadata")
    require(checkpoint.get("model") and not any("signal_gate" in k or "teacher" in k for k in checkpoint["model"]), "Unexpected gate/teacher state")
    result = {"method": method, "seed": seed, "checkpoint_sha256": files["checkpoint"]["sha256"], "selected_epoch": best["epoch"],
              "source_validation_accuracy": best["val_accuracy"], "parameters": EXPECTED_PARAMETERS[method],
              "attention_backend": saved.get("attention_backend", "manual"), "precision": meta["precision"]}
    if not load_model: del checkpoint; return None, result
    model = native.get_models(argparse.Namespace(**saved))
    if method == "lora": model.enable_qv_lora(8, saved.get("lora_alpha", 16), signal_gate=False)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(count == EXPECTED_PARAMETERS[method], "Constructed model trainable parameter count differs")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.requires_grad_(False).eval()
    return model, result


def idle_gpu():
    uuid = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip()
    require(uuid == EXPECTED_GPU, "Only the original A6000 GPU0 is authorized")
    active = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True).stdout.strip()
    require(not active, "GPU0 is busy; no inference started")

