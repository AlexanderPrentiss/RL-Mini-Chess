"""File conventions shared by the three pilot measurements."""
import argparse
import csv
from contextlib import contextmanager
from collections.abc import Callable, Iterator
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import platform
import tomllib

import torch

from neural_mcts.data.pilot import digest, directory_lock, read_json, write_json


def arguments(description: str) -> argparse.Namespace:
    """Parse the shared input and output paths for the three experiment scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def inputs(args: argparse.Namespace) -> tuple[dict, dict, dict[str, Path]]:
    """Freeze data/reference/checkpoint identities and timing environment at first use."""
    torch.set_num_threads(1)
    cfg = tomllib.loads(args.config.read_text())
    data_id = digest(args.data / "labels.parquet")
    refpath = args.data / "reference/reference.json"
    ref = read_json(refpath)
    if ref["protocol"]["dataset_id"] != data_id or ref["protocol"]["config"] != cfg:
        raise ValueError("Dataset or protocol differs from frozen reference")
    paths = {}
    for width in cfg["training"]["widths"]:
        for seed in cfg["training"]["seeds"]:
            tag = f"h{width}-s{seed}"
            labels = ["best"]
            if width == cfg["search"]["checkpoint_width"] and seed == cfg["training"]["seeds"][0]:
                labels += [f"epoch{e}" for e in cfg["search"]["intermediate_epochs"]]
            for checkpoint in labels:
                paths[f"{tag}-{checkpoint}"] = args.models / tag / f"{checkpoint}.pt"
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(run_id=args.out.name, config=cfg, dataset_id=data_id, reference_id=digest(refpath),
                checkpoints={name: digest(p) for name,p in paths.items()}, schema=1, device="cpu",
                torch_threads=torch.get_num_threads(), affinity=sorted(os.sched_getaffinity(0)),
                cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                         if l.startswith("model name")), platform=platform.platform(),
                python=platform.python_version(), versions={k:version(k) for k in
                    ("torch","numpy","pandas","pyarrow","pyffish","matplotlib")})
    if cfg["search"].get("pinned_binding"):
        from pyffish import _pyffish as pyffish
        binding = Path(pyffish.__file__)
        if binding.parent.resolve() != Path("artifacts/binding/pyffish").resolve():
            raise RuntimeError("M7 requires the pinned source build on PYTHONPATH")
        meta["binding_sha256"] = digest(binding)
    guard = args.out / "run.json"
    with directory_lock(args.out):
        if guard.exists():
            if read_json(guard) != meta:
                raise ValueError("Incompatible experiment run. Choose a new output directory.")
        else:
            write_json(guard, meta)
    return meta, ref, paths


@contextmanager
def append_trials(path: Path) -> Iterator[tuple[set[str], Callable[[str, dict], None]]]:
    """Serialize a single CSV writer. A newline commits one complete trial."""
    with path.open("ab+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        for line in iter(stream.readline, b""):
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell()-len(line))
                break
        with path.open() as f:
            reader = csv.DictReader(f)
            done = {row["trial_key"] for row in reader}
            fields = reader.fieldnames
        with path.open("a", newline="") as f:
            def save(key: str, row: dict):
                nonlocal fields
                if key in done:
                    raise ValueError("Duplicate trial")
                row = dict(trial_key=key, **row)
                writer = csv.DictWriter(f, fieldnames=fields or row.keys())
                if fields is None:
                    fields = list(row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                done.add(key)
            yield done, save
