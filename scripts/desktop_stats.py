"""Summarize the desktop pilot from saved artifacts, without running inference."""
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def main():
    data = Path("data/w1")
    run = Path("results/desktop")
    ref = read(data / "reference/reference.json")
    dev = ref["development"]
    actions = [d[k] for d in dev for k in ("low", "high")] + ref["benchmark"]
    raw = [r for a in actions for r in a["raw"].values()]
    stats = dict(labels=read(data / "diagnostics.json"),
                 generation_seconds=read(data / "generation.json")["seconds"],
                 development_agreement=sum(d["agreement"] for d in dev) / len(dev),
                 development_mean_change=statistics.mean(d["mean_change"] for d in dev),
                 development_rho=statistics.mean(d["rho"] for d in dev if d["rho"] is not None),
                 reference_actions=len(raw), reference_seconds=ref["seconds"],
                 reference_bounds=sum(r["bound"] is not None for r in raw),
                 selected_nodes=ref["chosen_nodes"], thresholds=ref["thresholds"])
    stats["training"] = [read(p) for p in sorted(Path("artifacts/desktop").glob("*/training.json"))]
    stats["scaling"] = []
    for n in (1, 2, 4):
        base = Path("data/scaling")
        t = float((base / f"{n}.time").read_text())
        g = read(base / f"w{n}/generation.json")
        d = read(base / f"w{n}/diagnostics.json")
        stats["scaling"].append(dict(workers=n, seconds=t, generation_seconds=g["seconds"],
            labels_per_wall_second=sum(d["counts"][s] for s in ("train","validation","test"))/t,
            logical_label_id=d["logical_label_id"]))
    (run / "desktop_stats.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
