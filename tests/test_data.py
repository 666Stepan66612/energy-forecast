import itertools
import json

import pandas as pd

from energy_forecast import ROOT, load_params
from energy_forecast.data import quality as Q
from energy_forecast.data.split import batch_ranges


def test_batch_ranges_cover_years_without_gaps():
    assert batch_ranges(2006, 2025, 5) == [(2006, 2010), (2011, 2015), (2016, 2020), (2021, 2025)]
    assert batch_ranges(2006, 2012, 5) == [(2006, 2010), (2011, 2012)]


def test_split_keeps_all_rows():
    m = json.loads((ROOT / load_params()["split"]["manifest"]).read_text(encoding="utf-8"))
    assert sum(f["rows"] for f in m["files"]) == m["source"]["rows"]
    years = [f["years"] for f in m["files"]]
    assert all(a[1] + 1 == b[0] for a, b in itertools.pairwise(years))


def _frame(**cols):
    base = {"country": ["A", "A", "B"], "year": [2000, 2001, 2001], "iso_code": ["AAA", "AAA", "BBB"],
            "population": [1e6, 1e6, 2e6], "primary_energy_consumption": [10.0, 11.0, 5.0],
            "energy_per_capita": [10_000.0, 11_000.0, 2_500.0]}
    base.update(cols)
    return pd.DataFrame(base)


def test_duplicate_key_is_critical():
    df = _frame(year=[2000, 2001, 2001], country=["A", "A", "A"])
    res = {c.id: c for c in Q.check(df)}
    assert res["D-01"].violations == 1 and res["D-01"].critical


def test_zero_target_and_jump_are_flagged():
    df = _frame(primary_energy_consumption=[10.0, 20.0, 0.0], energy_per_capita=[10_000.0, 20_000.0, 0.0])
    res = {c.id: c for c in Q.check(df)}
    assert res["D-04"].violations == 1
    assert res["D-08"].violations == 1  # рост A в 2 раза
    assert not res["D-04"].critical
