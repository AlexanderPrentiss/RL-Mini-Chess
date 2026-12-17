"""Audit M7 coverage, reference reliability and paired uncertainty from raw data."""
from pathlib import Path
import pandas as pd
import numpy as np
from neural_mcts.data.pilot import read_json, records, write_json

data, run = Path('data/m7'), Path('results/m7')
rows = records(data/'positions.jsonl')
pilot = records(Path('data/w1/positions.jsonl'))
keys = lambda rs: {tuple(x['fen'].split()[:2]) for x in rs}
assert not keys(rows) & keys(pilot)
assert len(keys(rows)) == len(rows) == 6310
assert len({r['generation_seed'] for r in rows}) == len({r['game_id'] for r in rows})
ref = read_json(data/'reference/reference.json')
dev = ref['development']
roots = ref['benchmark']
assert len({x['position']['game_id'] for x in roots}) == 40
assert ref['chosen_nodes'] == 48000
raw = [s for r in roots for s in r['raw'].values()]
info = dict(development_agreement=sum(d['agreement'] for d in dev)/len(dev),
    mean_change=float(np.mean([d['mean_change'] for d in dev])),
    defined_rho=sum(d['rho'] is not None for d in dev),
    mean_rho=float(np.mean([d['rho'] for d in dev if d['rho'] is not None])),
    benchmark_actions=len(raw), bounds=sum(x['bound'] is not None for x in raw),
    ties=sum(len(x['best']) > 1 for x in roots),
    saturated=sum(abs(x['value_target']) >= .95 for x in raw),
    training_seconds=sum(read_json(p)['seconds'] for p in Path('artifacts/m7').glob('*/training.json')),
    generation_seconds=read_json(data/'generation.json')['seconds'],
    reference_seconds=ref['seconds'])
write_json(run/'audit.json', info)
out = run/'analysis'
s = pd.read_csv(run/'simulations.csv')
t = pd.read_csv(run/'seconds.csv')
assert len(s)==4320 and len(t)==2400
t['late10'] = t.overshoot_seconds > .1*t.requested_budget
t['method'] = t.evaluator.str.split('-').str[0]
t.groupby(['method','requested_budget']).agg(fraction_over_110pct=('late10','mean'),
    p95_overrun_s=('overshoot_seconds',lambda x:x.quantile(.95)),
    max_overrun_s=('overshoot_seconds','max')).to_csv(out/'overshoot.csv')
diff = []
for budget,g in s[s.budget_type=='simulations'].groupby('requested_budget'):
    p = g.pivot_table(index='position_id',columns=g.evaluator.str.split('-').str[0],values='regret')
    for h in ('h16','h64','h256','h1024'):
        for base in ('material','rollout'):
            d = (p[base]-p[h]).to_numpy()
            draws = np.random.default_rng(539).choice(d,(5000,len(d))).mean(axis=1)
            lo,hi=np.quantile(draws,[.025,.975])
            diff.append(dict(budget=budget,width=h,baseline=base,reduction=d.mean(),lo=lo,hi=hi))
pd.DataFrame(diff).to_csv(out/'paired_widths.csv',index=False)
timed = []
for budget,g in t.groupby("requested_budget"):
    p = g.pivot_table(index="position_id", columns="method", values="regret")
    for h in ("h16","h64","h256","h1024"):
        d = (p["material"]-p[h]).to_numpy()
        draws = np.random.default_rng(539).choice(d,(5000,len(d))).mean(axis=1)
        lo,hi = np.quantile(draws,[.025,.975])
        timed.append(dict(seconds=budget,width=h,reduction=d.mean(),lo=lo,hi=hi))
pd.DataFrame(timed).to_csv(out/"paired_time.csv",index=False)
