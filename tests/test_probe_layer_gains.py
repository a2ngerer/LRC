"""Smoke test of experiments/probe_layer_gains.py (#165) at a tiny width."""
import numpy as np
import pytest

pg = pytest.importorskip("experiments.probe_layer_gains")


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(pg, "budget_size", lambda task, wiring, cell, kw: 8)
    monkeypatch.setattr(pg, "JAC_N", 4)
    monkeypatch.setattr(pg, "GRAD_STEPS", 2)


def test_samemask_rows(tiny):
    df = pg.run("duffing", "samemask", [0], ["real"], grad=True)
    assert set(df["arm"]) == {"ltc_at_lrc", "lrc"}
    row = df[df["arm"] == "lrc"].iloc[0]
    assert np.isclose(row["gact_command_from_inter"],
                      row["S_command"] / row["S_inter"])
    assert np.isfinite(row["gj_command_from_inter"])
    assert 0 <= row["box_viol"] <= 1 and row["upd10"] > 0


def test_calcheck_matches_registry(tiny):
    df = pg.run("duffing", "calcheck", [0], ["real"], grad=False)
    assert (df["max_param_diff"] < 1e-5).all()
    assert (df["max_state_diff"] < 1e-4).all()
