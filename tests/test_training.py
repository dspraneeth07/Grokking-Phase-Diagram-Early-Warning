"""Training engine: log schema, ensemble invariance, early termination, resume and reproducibility (CPU, MLP)."""
import pandas as pd
import pytest
import torch

from grokwatch.training import LOG_COLUMNS, EngineConfig, Group, RunSpec, train_group

DEV = torch.device("cpu")


def spec(rid, wd, s, steps=300, bs=0, op="add", fam="mlp"):
    return RunSpec(rid, "test", fam, op, s, 1000 + s, s, 0.5, wd, 1.0, 1e-3, bs, "all", steps)


def ec(**kw):
    base = dict(mlp=dict(width=64), transformer=dict(d_model=32, n_heads=4, d_mlp=64), checkpoint_every=100,
                post_grok_steps=10_000)
    base.update(kw)
    return EngineConfig(**base)


def logs(out, rid):
    return pd.read_csv(out / "logs" / f"{rid}.csv")


def test_log_schema_and_intervals(tmp_path):
    train_group("g", [spec("a", 1.0, 0)], ec(), tmp_path, DEV)
    d = logs(tmp_path, "a")
    assert list(d.columns) == LOG_COLUMNS
    assert d["step"].tolist() == list(range(0, 301, 100))
    assert d["run_id"].eq("a").all() and d["optimizer_step"].tolist() == [0, 100, 200, 300]
    assert d[["train_accuracy", "test_accuracy", "parameter_l2_norm", "fourier_embedding_top5"]].notna().all().all()
    assert (tmp_path / "groups" / "g.json").exists() and not (tmp_path / "checkpoints" / "g.pt").exists()


def test_failed_runs_keep_full_logs(tmp_path):
    # wd = 0 and a short budget: the run never groks, and its whole trajectory is still written
    train_group("g", [spec("a", 0.0, 0)], ec(), tmp_path, DEV)
    assert len(logs(tmp_path, "a")) == 4


def test_ensemble_membership_does_not_change_a_run(tmp_path, float64):
    train_group("pair", [spec("a", 1.0, 0), spec("b", 0.1, 1)], ec(), tmp_path / "x", DEV)
    train_group("solo", [spec("a", 1.0, 0)], ec(), tmp_path / "y", DEV)
    a, b = logs(tmp_path / "x", "a"), logs(tmp_path / "y", "a")
    close(a, b)


def close(a, b):
    """In float64 a run's trajectory does not depend on which other runs share its ensemble or when they stop: the
    logged values are identical. (In float32 the batched kernels round differently for different ensemble sizes and
    Adam amplifies the rounding, about 1e-3 relative after 300 updates; the float64 check shows nothing more.)"""
    cols = [c for c in a.columns if c not in ("elapsed_seconds", "peak_memory_mb")]
    pd.testing.assert_frame_equal(a[cols], b[cols])


@pytest.fixture
def float64():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


class StopB(Group):
    def _terminate(self):
        if self.step == 100 and len(self.specs) == 2:
            return self._finish([1], "test")
        return None


def test_stopping_one_run_does_not_change_the_others(tmp_path, float64):
    for bs in (0, 64):
        g = StopB([spec("a", 1.0, 0, bs=bs), spec("b", 0.1, 1, bs=bs)], ec(), tmp_path / f"x{bs}", DEV)
        for d in ("logs", "weights", "checkpoints", "groups"):
            (tmp_path / f"x{bs}" / d).mkdir(parents=True, exist_ok=True)
        g._name = "g"
        g.run()
        assert len(logs(tmp_path / f"x{bs}", "b")) == 2                      # stopped at step 100
        train_group("solo", [spec("a", 1.0, 0, bs=bs)], ec(), tmp_path / f"y{bs}", DEV)
        a, s = logs(tmp_path / f"x{bs}", "a"), logs(tmp_path / f"y{bs}", "a")
        assert len(a) == len(s) == 4
        close(a, s)


class Crash(Exception):
    pass


def test_resume_reproduces_uninterrupted_run(tmp_path, monkeypatch):
    specs = [spec("a", 1.0, 0, bs=64), spec("b", 0.3, 1, bs=64)]
    train_group("g", specs, ec(), tmp_path / "full", DEV)
    orig = Group._checkpoint

    def crash_after_first(self):
        orig(self)
        raise Crash()

    monkeypatch.setattr(Group, "_checkpoint", crash_after_first)
    with pytest.raises(Crash):
        train_group("g", specs, ec(), tmp_path / "resumed", DEV)
    monkeypatch.setattr(Group, "_checkpoint", orig)
    assert (tmp_path / "resumed" / "checkpoints" / "g.pt").exists()
    train_group("g", specs, ec(), tmp_path / "resumed", DEV)
    for rid in ("a", "b"):
        x = logs(tmp_path / "full", rid).drop(columns=["elapsed_seconds", "peak_memory_mb"])
        y = logs(tmp_path / "resumed", rid).drop(columns=["elapsed_seconds", "peak_memory_mb"])
        pd.testing.assert_frame_equal(x, y)


def test_rerun_is_identical(tmp_path):
    for d in ("p", "q"):
        train_group("g", [spec("a", 1.0, 0, fam="transformer", steps=100)], ec(), tmp_path / d, DEV)
    x = logs(tmp_path / "p", "a").drop(columns=["elapsed_seconds", "peak_memory_mb"])
    y = logs(tmp_path / "q", "a").drop(columns=["elapsed_seconds", "peak_memory_mb"])
    pd.testing.assert_frame_equal(x, y)


def test_unmirrored_mask():
    g = Group([spec("a", 1.0, 0)], ec(), None, DEV)
    p = 97
    tm, um = g.train_mask[0], g.unmirrored[0]
    i = torch.nonzero(um)[:50, 0]
    a, b = i // p, i % p
    assert not tm[i].any() and not tm[b * p + a].any()
