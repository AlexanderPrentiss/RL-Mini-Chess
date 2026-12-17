# M7 desktop measurements

Reproduction from repository root with the README engine revision 4779441312a5ddfbee5e340ce46a6b95d23cd421, activated Python 3.12 research environment, CUDA torch 2.14.0+cu130, FAIRY_STOCKFISH_PATH set, and the original data/w1/positions.jsonl (or regenerate with configs/desktop.toml). Use a fresh destination for a new run.

```bash
nice -n 15 python -m pip install --no-deps --target artifacts/binding .local-engine
bash scripts/m7.sh
```

Use the installed PyPI pyffish 0.0.91 for generation and the pinned source build for decisions. Both report 0.0.91. The latter exactly replicated 220 pilot decisions including action scores. Cross-run latency comparisons are confounded by the binding change. The first timing launch stopped before any trials because the guard expected a top-level module. The corrected guard fingerprints the compiled extension inside its package. Four single-thread engine workers, CUDA-resident FP32 training, then isolated one-thread CPU decisions pinned to logical CPU 2 at nice 15. No parallel jobs during measurement. Preserve the same environment to resume. Incomplete training widths require moving the partial directory before retry. Complete widths, engine labels, reference roots and completed trials are reused.

## Checks and denominators

- 45 tests passed. 4,000 fixed-simulation decisions, 320 greedy decisions, 2,400 soft-deadline decisions verified. Figures and tables rebuilt byte-identically from saved measurements. Local raw files under results/m7, data/m7 and artifacts/m7. Regenerate figures with the analysis command in scripts/m7.sh, then run scripts/audit_m7.py.
- 339/43/41 games for train/validation/test. 20 development and 40 independent benchmark roots. All 6,310 encodings unique and excluded from pilot encodings. History retained for adjudication but absent from features. 623 bounds retained as numeric labels, 3,915 saturated at absolute value ≥.95. Paired 6k/24k training check, 150 positions, MAE .0353, five sign changes. Label seconds in diagnostics are summed call durations across workers.
- Development 12k/48k top-set overlap 17/20, mean absolute change .0557, mean rank correlation .945 on 16 defined roots. Always used 48k for benchmark actions, 377 scores, zero bounds, 201 saturated, 16 tied roots. Finite-budget teacher and judge share the same engine.
- Each root weighted equally after averaging seeds. Paired reductions are baseline minus neural regret, 5,000 paired root bootstrap draws, pointwise 95% intervals. Width summaries use 2,000 draws. Seed variability and multiple comparisons are outside these intervals.
- Prespecified .20/.30 from pilot results, added 8 and 24 to 16/32/64. At .30 material first passed at 32, all widths at 16. Material/neural mean latency ratios 1.20/1.19/1.11/.64 in ascending width order. Rollout never passed. No fixed-simulation method passed .20. First crossings depend on the grid and curves are nonmonotone.
- Soft deadlines changed to 25/100/250 ms after the faster binding check. Rollout exceeded 110% of target in 80%/43.75%/1.25% of trials. See overshoot.csv. At 250 ms every paired neural versus material interval includes zero. At the shortest deadline multiple comparisons already hit the threshold floor.
