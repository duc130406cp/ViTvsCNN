import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


MANIFEST = Path("results/artifacts.json")
CODE_COMMIT = "8e9d3761484ed6cfbed622b6b8727489a473f8ab"
REPOSITORY = "duc130406cp/ViTvsCNN"


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def github_token():
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    reply = subprocess.run(
        ["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
        text=True, capture_output=True, check=True,
    )
    credentials = dict(line.split("=", 1) for line in reply.stdout.splitlines() if "=" in line)
    if not credentials.get("password"):
        raise RuntimeError("Authenticate Git for GitHub or set GH_TOKEN for this private repository")
    return credentials["password"]


def write_archive(destination, paths):
    files = {}
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in paths:
            with path.open("rb") as stream:
                digest = sha256(stream)
            name = path.as_posix()
            files[name] = {"sha256": digest, "bytes": path.stat().st_size}
            archive.write(path, name)
    with destination.open("rb") as stream:
        return files, sha256(stream)


def pack_t4(destination, manifest):
    """Package the week-4 runs: E0 seeds 1-2, E1 and E3, with best/last checkpoints and logs."""
    from scripts.make_main_table import read_runs
    from src.distill import distill_source_id
    from src.experiment import source_id

    if destination.exists():
        raise FileExistsError(destination)
    runs_dir = Path("runs")
    runs = [run for seed in (1, 2) for run in read_runs(runs_dir, "E0", "v1", seed)]
    runs += list(read_runs(runs_dir, "E1", "v1", 0))
    runs += [run for seed in (0, 1, 2) for run in read_runs(runs_dir, "E3", "v1", seed)]
    baseline = [run for run in runs if run["config"]["experiment"] != "E3"]
    distilled = [run for run in runs if run["config"]["experiment"] == "E3"]
    if len(baseline) != 14 or len(distilled) != 3:
        raise ValueError(f"Expected 14 E0/E1 and 3 E3 completed runs, found {len(baseline)} and {len(distilled)}")
    if {run["source_id"] for run in baseline} != {source_id()}:
        raise ValueError("E0/E1 runs do not match the recorded training source")
    if {run["source_id"] for run in distilled} != {distill_source_id()}:
        raise ValueError("E3 runs do not match the current distillation source")
    paths = [runs_dir / "t4_log.txt"]
    for run in runs:
        directory = runs_dir / run["run_id"]
        paths.extend(directory / name for name in ("validation.json", "best.pt", "last.pt"))
        paths.extend(sorted((directory / "tensorboard").glob("events.out.tfevents.*")))
    files, digest = write_archive(destination, paths)
    metadata = {
        "repository": REPOSITORY, "tag": "t4-v1", "requires": "t1-t3-v1",
        "training_source_id": source_id(), "distillation_source_id": distill_source_id(),
        "recorded_commit": sorted({run["commit"] for run in runs}),
        "hardware": sorted({run["environment"]["hardware"] for run in runs}),
        "runs": sorted(run["run_id"] for run in runs),
        "filename": destination.name, "sha256": digest, "bytes": destination.stat().st_size,
        "files": files,
    }
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(files)} files, {metadata['bytes']} bytes, SHA256 {digest}")


def pack_t5(destination, manifest, runs_dir=Path("runs"), test_log=Path("results/test_eval_log.txt")):
    """Package the 4 E2 Mixup runs, all 27 test.json records, and results/test_eval_log.txt."""
    from scripts.make_t4_tables import load_runs
    from src.mixup import mixup_source_id

    if destination.exists():
        raise FileExistsError(destination)
    runs = load_runs(runs_dir, "v1")
    e2_runs = [run for (exp, _, _, _), run in sorted(runs.items()) if exp == "E2"]
    if len(e2_runs) != 4:
        raise ValueError(f"Expected 4 completed E2 runs, found {len(e2_runs)}")
    if {run["source_id"] for run in e2_runs} != {mixup_source_id()}:
        raise ValueError("E2 runs do not match the current Mixup source")
    confirm = [run for (exp, _, _, _), run in sorted(runs.items()) if exp in {"E0", "E1", "E2", "E3"}]
    if len(confirm) != 27:
        raise ValueError(f"Expected 27 completed confirmation runs (E0-E3), found {len(confirm)}")
    if not test_log.is_file():
        raise FileNotFoundError(f"Missing test evaluation log: {test_log}")
    paths = [test_log]
    for run in e2_runs:
        directory = runs_dir / run["run_id"]
        paths.extend(directory / name for name in ("validation.json", "best.pt", "last.pt"))
        paths.extend(sorted((directory / "tensorboard").glob("events.out.tfevents.*")))
    for run in confirm:
        test_file = runs_dir / run["run_id"] / "test.json"
        if not test_file.is_file():
            raise FileNotFoundError(f"Missing test evaluation file: {test_file}")
        paths.append(test_file)
    files, digest = write_archive(destination, paths)
    metadata = {
        "repository": REPOSITORY, "tag": "t5-v1", "requires": ["t1-t3-v1", "t4-v1"],
        "mixup_source_id": mixup_source_id(),
        "e2_runs": sorted(run["run_id"] for run in e2_runs),
        "test_runs": sorted(run["run_id"] for run in confirm),
        "filename": destination.name, "sha256": digest, "bytes": destination.stat().st_size,
        "files": files,
    }
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(files)} files, {metadata['bytes']} bytes, SHA256 {digest}")


def pack(destination):
    from scripts.make_main_table import read_runs
    from src.experiment import source_id

    if destination.exists():
        raise FileExistsError(destination)
    runs = list(read_runs(Path("runs"), "pilot", "pilot-v1", 2026))
    runs += list(read_runs(Path("runs"), "E0", "v1", 0))
    if len(runs) != 10 or {run["source_id"] for run in runs} != {source_id()}:
        raise ValueError("Expected ten completed runs from the recorded training source")
    paths = [Path("data/splits.npz"), *sorted(Path("runs").glob("seed0_*"))]
    for run in runs:
        directory = Path("runs") / run["run_id"]
        paths.extend(directory / name for name in ("validation.json", "best.pt", "last.pt"))
        paths.extend(sorted((directory / "tensorboard").glob("events.out.tfevents.*")))
    paths.extend(sorted(Path("runs/timing").glob("*/validation.json")))
    files, digest = write_archive(destination, paths)
    metadata = {
        "repository": REPOSITORY, "tag": "t1-t3-v1", "code_commit": CODE_COMMIT,
        "training_source_id": source_id(), "recorded_parent_commit": runs[0]["commit"],
        "filename": destination.name, "sha256": digest, "bytes": destination.stat().st_size,
        "files": files,
    }
    MANIFEST.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Packed {len(files)} files, {metadata['bytes']} bytes, SHA256 {digest}")


def fetch(archive_path, manifest=None):
    manifest = manifest or MANIFEST
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if archive_path is None:
        if "api_url" not in metadata:
            raise ValueError(f"{manifest} has no release download yet; pass --archive with the local ZIP")
        archive_path = Path("runs") / metadata["filename"]
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            request = urllib.request.Request(metadata["api_url"], headers={"Accept": "application/octet-stream"})
            request.add_unredirected_header("Authorization", "Bearer " + github_token())
            temporary = archive_path.with_suffix(".download")
            try:
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
                with temporary.open("rb") as stream:
                    if sha256(stream) != metadata["sha256"]:
                        raise ValueError("Downloaded artifact checksum mismatch")
                os.replace(temporary, archive_path)
            finally:
                temporary.unlink(missing_ok=True)
    with archive_path.open("rb") as stream:
        if sha256(stream) != metadata["sha256"]:
            raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(metadata["files"]):
            raise ValueError("Archive file list differs from the manifest")
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe archive path: {name}")
            target = Path(name)
            if not target.resolve().is_relative_to(Path.cwd().resolve()):
                raise ValueError(f"Archive path escapes the workspace: {name}")
            with archive.open(name) as stream:
                if sha256(stream) != metadata["files"][name]["sha256"]:
                    raise ValueError(f"File checksum mismatch: {name}")
            if target.exists():
                with target.open("rb") as stream:
                    if sha256(stream) != metadata["files"][name]["sha256"]:
                        raise FileExistsError(f"Existing artifact differs: {name}")
        for name in names:
            target = Path(name)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                try:
                    with archive.open(name) as stream:
                        shutil.copyfileobj(stream, temporary)
                    temporary.close()
                    os.replace(temporary.name, target)
                finally:
                    temporary.close()
                    Path(temporary.name).unlink(missing_ok=True)
    print(f"Restored {len(names)} verified files")


def verify(device_name):
    import torch
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from scripts.make_main_table import read_runs
    from src.data import train_loaders
    from src.experiment import evaluate
    from src.models import build_model

    metadata = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in metadata["files"].items():
        with Path(name).open("rb") as stream:
            if sha256(stream) != expected["sha256"]:
                raise ValueError(f"Artifact changed: {name}")
    runs = list(read_runs(Path("runs"), "pilot", "pilot-v1", 2026))
    runs += list(read_runs(Path("runs"), "E0", "v1", 0))
    if len(runs) != 10:
        raise ValueError("Expected ten completed validation runs")
    device = torch.device(device_name) if device_name else None
    for run in runs:
        directory = Path("runs") / run["run_id"]
        saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        best = max(run["history"], key=lambda epoch: (epoch["val_accuracy"], -epoch["val_loss"]))
        if saved["validation"] != best or run["best_epoch"] != best["epoch"]:
            raise ValueError(f"Checkpoint differs from metrics: {directory}")
        events = EventAccumulator(str(directory / "tensorboard"))
        events.Reload()
        if len(events.Scalars("val_accuracy")) != run["config"]["epochs"]:
            raise ValueError(f"Incomplete TensorBoard log: {directory}")
        if run["source_id"] != metadata["training_source_id"]:
            raise ValueError(f"Training source mismatch: {directory}")
        if device and run["config"]["experiment"] == "E0":
            config = run["config"]
            model = build_model(config["model"], config["use_pos"]).to(device, memory_format=torch.channels_last)
            model.load_state_dict(saved["model"])
            _, loader, split = train_loaders(Path("data"), Path("data/splits.npz"), run["fraction"], 128, 0, device.type == "cuda")
            _, accuracy = evaluate(model, loader, device, config["amp"] and device.type == "cuda")
            tolerance = 1e-6 if device.type == "cuda" else 0.002
            if split != run["split_id"] or abs(accuracy - run["best_val_accuracy"]) > tolerance:
                raise ValueError(f"Validation differs by more than {100 * tolerance} percentage points: {directory}")
            print(f"{run['run_id']} validation {accuracy:.4f}")
    print("Verified ten runs, checkpoints, split, source and TensorBoard logs")


def main():
    parser = argparse.ArgumentParser(description="Package, restore and verify the T1-T3 artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pack_parser = subparsers.add_parser("pack")
    pack_parser.add_argument("--output", type=Path, default=Path("runs/t1-t3-artifacts.zip"))
    pack_t4_parser = subparsers.add_parser("pack-t4")
    pack_t4_parser.add_argument("--output", type=Path, default=Path("runs/t4-artifacts.zip"))
    pack_t4_parser.add_argument("--manifest", type=Path, default=Path("results/artifacts_t4.json"))
    pack_t5_parser = subparsers.add_parser("pack-t5")
    pack_t5_parser.add_argument("--output", type=Path, default=Path("runs/t5-artifacts.zip"))
    pack_t5_parser.add_argument("--manifest", type=Path, default=Path("results/artifacts_t5.json"))
    fetch_parser = subparsers.add_parser("fetch")
    fetch_parser.add_argument("--archive", type=Path)
    fetch_parser.add_argument("--manifest", type=Path, help=f"Default: {MANIFEST}")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.output)
    elif args.command == "pack-t4":
        pack_t4(args.output, args.manifest)
    elif args.command == "pack-t5":
        pack_t5(args.output, args.manifest)
    elif args.command == "fetch":
        fetch(args.archive, args.manifest)
    else:
        verify(args.device)


if __name__ == "__main__":
    main()
