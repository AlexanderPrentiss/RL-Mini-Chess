"""Regenerate pilot tables and figures from saved CSV and JSON measurements only."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

COLORS = {"rollout":"#6c547e", "material":"#585c61", "h16":"#087e82", "h64":"#c45425", "h256":"#315baa", "h1024":"#93732d"}


def title(name: str) -> str:
    if "-s" in name:
        width, seed, checkpoint = name.split("-")
        return f"H={width[1:]} · {seed[1:]} · {checkpoint}"
    return f"H={name[1:]}" if name.startswith("h") else name.capitalize()


def interval(values: pd.Series) -> tuple[float, float]:
    """Percentile interval resampling positions, using the same draws across paired methods."""
    samples = values.sort_index().to_numpy()
    indices = np.random.default_rng(539).integers(len(samples), size=(2000, len(samples)))
    return tuple(np.quantile(samples[indices].mean(axis=1), [.025,.975]))


def summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    trials = trials.assign(budget=trials.requested_budget.fillna(0))
    for (kind, name, budget), g in trials.groupby(["budget_type","evaluator","budget"]):
        pos = g.groupby("position_id").mean(numeric_only=True)
        lo, hi = interval(pos.regret)
        rows.append(dict(kind=kind, name=name, budget=budget, n_positions=len(pos), trials=len(g),
            mean_regret=pos.regret.mean(), median_regret=pos.regret.median(), lo=lo, hi=hi,
            agreement=pos.best_action_agreement.mean(), mean_ms=pos.elapsed_seconds.mean()*1000,
            median_ms=g.elapsed_seconds.median()*1000, p90_ms=g.elapsed_seconds.quantile(.9)*1000,
            mean_completed=pos.completed_simulations.mean(), mean_overshoot_ms=pos.overshoot_seconds.mean()*1000,
            mean_eval_ms=pos.evaluator_seconds.mean()*1000, calls=g.evaluator_calls.sum(),
            truncated=g.rollout_truncations.sum(), mean_rho=pos.rank_rho.mean(), undefined_rho=pos.rank_rho.isna().sum() if kind=="greedy" else None))
    return pd.DataFrame(rows)


def substitution(summary_rows: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    """Compare first passing tested budgets; missing crossings remain explicitly censored."""
    output = []
    for kind in ("simulations","seconds"):
        df = summary_rows[summary_rows.kind==kind]
        for delta in thresholds:
            first = df[df.mean_regret<=delta].sort_values("budget").drop_duplicates("name").set_index("name")
            for net in sorted(n for n in df.name.unique() if n.startswith("h")):
                for base in ("rollout","material"):
                    crossed = net in first.index and base in first.index
                    output.append(dict(kind=kind, threshold=delta, baseline=base, model=net,
                        status="reached" if crossed else "not reached",
                        baseline_budget=first.at[base,"budget"] if base in first.index else None,
                        model_budget=first.at[net,"budget"] if net in first.index else None,
                        budget_ratio=first.at[base,"budget"]/first.at[net,"budget"] if crossed else None,
                        latency_ratio=first.at[base,"mean_ms"]/first.at[net,"mean_ms"] if crossed else None))
    return pd.DataFrame(output)


def export(fig, out: Path, stem: str) -> None:
    for ax in fig.axes:
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(out/f"{stem}.svg", metadata={"Date":None}, bbox_inches="tight")
    fig.savefig(out/f"{stem}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads(args.reference.read_text())
    meta = json.loads((args.run/"run.json").read_text())
    if sha256(args.reference.read_bytes()).hexdigest()!=meta["reference_id"]:
        raise ValueError("Reference and trial fingerprints differ")
    plt.rcParams.update({"svg.hashsalt":"gardner", "axes.spines.top":False, "axes.spines.right":False,
                         "axes.grid":True, "axes.axisbelow":True, "grid.alpha":.2, "font.size":10})
    acc = pd.read_csv(args.run/"accuracy.csv")
    sim = pd.read_csv(args.run/"simulations.csv")
    timed = pd.read_csv(args.run/"seconds.csv")
    table = summary(pd.concat([sim,timed],ignore_index=True))
    table.to_csv(out/"decisions.csv",index=False)
    # Weight each position equally after averaging over the prespecified training/search seeds.
    primary_rows = pd.concat([sim,timed],ignore_index=True)
    primary_rows = primary_rows[~primary_rows.evaluator.str.contains("epoch")].copy()
    primary_rows["evaluator"] = primary_rows.evaluator.str.split("-").str[0]
    families = summary(primary_rows)
    families.to_csv(out/"width_decisions.csv", index=False)
    substitution(families,ref["thresholds"]).to_csv(out/"width_substitution.csv",index=False)
    substitution(table,ref["thresholds"]).to_csv(out/"substitution.csv",index=False)
    g = sim[sim.budget_type=="greedy"].set_index(["position_id","evaluator"])
    fixed = sim[sim.budget_type=="simulations"]
    largest = fixed.requested_budget.max()
    paired = fixed[fixed.requested_budget==largest].groupby(["position_id","evaluator"]).mean(numeric_only=True)
    reference_scores = {r["position"]["position_id"]:r["scores"] for r in ref["benchmark"]}
    g = g.copy()
    g["epsilon"] = [max(abs(v - reference_scores[pid][a]) for a,v in json.loads(scores).items())
                    for (pid, _), scores in g.action_scores.items()]
    g["certified"] = (g.action_gap > 2*g.epsilon)
    assert (g.regret <= 2*g.epsilon + 1e-8).all()
    pairs = paired.drop(columns=["rank_rho"]).merge(g[["regret","rank_rho","best_action_agreement","epsilon","certified"]],left_index=True,right_index=True,suffixes=("","_greedy"),how="inner").reset_index()
    pairs["gain"] = pairs.regret_greedy-pairs.regret
    pairs["gap_bin"] = pd.cut(pairs.action_gap, [-1,1e-8,.10,2],
                              labels=["Tied","Small (≤0.10)","Large (>0.10)"])
    pairs.to_csv(out/"paired_greedy.csv",index=False)
    gaps = pairs.groupby(["evaluator","gap_bin"],observed=True).agg(n=("gain","size"),
        mean_gap=("action_gap","mean"),greedy_regret=("regret_greedy","mean"),
        search_regret=("regret","mean"),gain=("gain","mean"),rho=("rank_rho","mean"),
        agreement=("best_action_agreement","mean"),greedy_agreement=("best_action_agreement_greedy","mean"))
    gaps.to_csv(out/"gaps.csv")
    differences = []
    for budget, group in fixed.groupby("requested_budget"):
        pivot = group.pivot_table(index="position_id", columns="evaluator", values="regret")
        for model in (col for col in pivot if col.endswith("-best")):
            for baseline in ("rollout","material"):
                delta = pivot[baseline]-pivot[model]
                lo, hi = interval(delta)
                differences.append(dict(budget=budget, model=model, baseline=baseline,
                                        mean_regret_reduction=delta.mean(), lo=lo, hi=hi))
    pd.DataFrame(differences).to_csv(out/"paired_differences.csv",index=False)
    best = (acc[acc.checkpoint.str.endswith("-best")].groupby(["width","parameters"],as_index=False)
            .mean(numeric_only=True).sort_values("width"))
    n = len(ref["benchmark"])
    stage = "M7" if meta["config"]["search"].get("pinned_binding") else "Preliminary pilot"
    curves = pd.read_csv(args.run/"training_curves.csv")
    fig, ax = plt.subplots(figsize=(6.6,3.8), layout="constrained")
    for model, trace in curves.groupby("model"):
        color = COLORS.get(model.split("-")[0])
        ax.plot(trace.epoch, trace.train_mse, color=color, linestyle="--", label=f"{model} train")
        ax.plot(trace.epoch, trace.validation_mse, color=color, label=f"{model} validation")
    ax.set(xlabel="Epoch", ylabel="Mean squared error")
    dc = meta["config"]["data"]
    ax.set_title(f"{stage} · Learning curves · {dc['train']} training and {dc['validation']} validation positions")
    ax.legend(fontsize=8)
    export(fig,out,"training")
    errors = []
    for name in acc.checkpoint:
        predictions = pd.read_csv(args.run/"heldout"/f"{name}.csv")
        errors.append(predictions.assign(checkpoint=name, squared_error=(predictions.prediction-predictions.target)**2))
    pd.concat(errors).groupby(["checkpoint","game_id"]).agg(n=("squared_error","size"),
        mse=("squared_error","mean")).to_csv(out/"per_game_mse.csv")
    fig, axs = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    for ax,field,ylabel in zip(axs,["mse","inference_us"],["Held-out MSE","Median CPU forward (µs)"]):
        ax.plot(best.parameters,best[field],marker="o",color="#087e82")
        ax.set(xscale="log",xlabel="Trainable parameters",ylabel=ylabel)
        ax.set_xticks(best.parameters,[f"{int(p):,}\nH={w}" for p,w in zip(best.parameters,best.width)])
    fig.suptitle(f"{stage} · Validation-selected checkpoints · {int(best.n.iloc[0])} held-out positions · 200 forwards/model")
    export(fig,out,"capacity")
    fig, axs = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    primary = families[families.kind=="simulations"]
    for name, t in primary.groupby("name"):
        t=t.sort_values("budget")
        color=COLORS.get(name.split("-")[0])
        for ax,field,xlabel in zip(axs,["budget","mean_ms"],["Completed simulations","Mean decision time (ms)"]):
            ax.plot(t[field],t.mean_regret,marker="o",label=title(name),color=color)
            ax.set(xscale="log",xlabel=xlabel,ylabel="Mean reference regret")
        axs[0].fill_between(t.budget,t.lo,t.hi,color=color,alpha=.09)
    axs[0].set_xticks(sorted(primary.budget.unique()),[f"{b:g}" for b in sorted(primary.budget.unique())])
    axs[1].legend(fontsize=8)
    fig.suptitle(f"{stage} · Fresh UCT decisions · {n} paired positions · shaded 95% position bootstrap")
    export(fig,out,"search_efficiency")
    fig, axs = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    primary_time=families[families.kind=="seconds"]
    for name, t in primary_time.groupby("name"):
        color=COLORS.get(name.split("-")[0])
        t = t.sort_values("budget")
        axs[0].plot(t.mean_ms,t.mean_regret,color=color,marker="o",label=title(name))
        axs[1].plot(t.budget*1000,t.mean_completed,marker="o",color=color)
    axs[0].set(xlabel="Actual mean latency (ms)",ylabel="Mean reference regret")
    axs[1].set(xlabel="Requested deadline (ms)",ylabel="Mean completed simulations")
    axs[0].legend(fontsize=8)
    deadlines = ", ".join(f"{b*1000:g}" for b in sorted(primary_time.budget.unique()))
    fig.suptitle(f"{stage} · Fixed deadline · {deadlines} ms · {n} positions per method")
    export(fig,out,"fixed_time")
    fig, axs = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name, t in pairs[pairs.evaluator.str.endswith("-best")].groupby("evaluator"):
        color=COLORS.get(name.split("-")[0])
        axs[0].scatter(t.action_gap,t.gain,label=title(name),color=color,alpha=.75)
    axs[0].axhline(0,color="gray",linewidth=1)
    axs[0].set(xlabel="Reference action gap",ylabel=f"Greedy regret − {largest:g}-simulation regret")
    axs[0].legend(fontsize=8)
    prefix = f"h{meta['config']['search']['checkpoint_width']}-s{meta['config']['training']['seeds'][0]}-"
    for name, t in table[(table.kind=="simulations") & (table.name.str.startswith(prefix))].groupby("name"):
        val=acc.set_index("checkpoint").loc[name,"validation_mse"]
        axs[1].plot(t.budget,t.mean_regret,marker="o",linestyle="--" if name.endswith("epoch5") else "-",
                    label=f"{name.split('-')[-1]} (val {val:.3f})")
    axs[1].set(xlabel="Completed simulations",ylabel="Mean reference regret",xscale="log")
    axs[1].set_xticks(sorted(primary.budget.unique()),[f"{b:g}" for b in sorted(primary.budget.unique())])
    axs[1].legend(fontsize=8)
    fig.suptitle(f"{stage} · Action gaps and fixed-width checkpoints · {n} positions per decision curve")
    export(fig,out,"gaps_checkpoints")


if __name__ == "__main__":
    main()
