"""Time the same cached benchmark protocol in fresh folders at each pool size."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def logical(r):
    return [d[k]["raw"] for d in r["development"] for k in ("low", "high")] + [
        d["raw"] for d in r["benchmark"]]


if __name__ == "__main__":
    base = Path("data/w1")
    expected = logical(json.loads((base / "reference/reference.json").read_text()))
    with Path("results/desktop/reference_speed.jsonl").open("x") as f:
        for n in (1, 2, 4):
            dest = base / f"reference-speed-{n}"
            if dest.exists():
                raise FileExistsError(dest)
            start = perf_counter()
            subprocess.run([sys.executable, "experiments/prepare_reference.py",
                            "--config", "configs/desktop.toml", "--data", str(base),
                            "--out", str(dest)], env=dict(os.environ, GARDNER_WORKERS=str(n)), check=True)
            elapsed = perf_counter() - start
            r = json.loads((dest / "reference.json").read_text())
            assert logical(r) == expected
            nodes = sum(a["label_nodes_actual"] for root in expected for a in root.values())
            actions = sum(map(len, expected))
            print(json.dumps(dict(workers=n, seconds=elapsed, actions=actions, actual_nodes=nodes,
                                  actions_per_second=actions/elapsed, nodes_per_second=nodes/elapsed)),
                  file=f, flush=True)
