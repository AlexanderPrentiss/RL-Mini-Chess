import importlib.util
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")


def test_substitution_uses_first_tested_crossing_and_censors_missing():
    path = Path(__file__).resolve().parents[1] / "analysis/plot_pilot.py"
    spec = importlib.util.spec_from_file_location("plot_pilot", path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    rows = []
    for name, regrets in {"h16":[.4,.9,.2], "material":[.6,.3,.1], "rollout":[.9,.7,.6]}.items():
        for budget, regret in zip([4,16,64],regrets):
            rows.append(dict(kind="simulations", name=name, budget=budget, mean_regret=regret,
                             mean_ms=2*budget))
    result = analysis.substitution(pd.DataFrame(rows), [.5]).set_index("baseline")
    assert result.loc["material","budget_ratio"] == result.loc["material","latency_ratio"] == 4
    assert result.loc["rollout","status"] == "not reached"
    assert pd.isna(result.loc["rollout","budget_ratio"])
