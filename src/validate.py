"""Compare fresh computations with the archived paper data and check invariants."""

import math

import numpy as np


def compare(actual, expected, path, errors):
    """Check every stored reference field. Results can have extra diagnostics."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value, f"{path}.{key}", errors)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AssertionError(f"{path} has {len(actual)} entries, expected {len(expected)}")
        for i, (x, y) in enumerate(zip(actual, expected)):
            compare(x, y, f"{path}[{i}]", errors)
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9):
            raise AssertionError(f"{path} is {actual}, expected {expected}")
        errors.append(abs(actual - expected))
    elif actual != expected:
        raise AssertionError(f"{path} is {actual}, expected {expected}")


def validate(name, data, reference, folder):
    errors = []
    details = {}
    if name == "stability":
        # Check counts at both iteration cutoffs and recompute the selection rule.
        differences = []
        for cell, expected in zip(data["cells"], reference["cells"], strict=True):
            compare(cell, {k: expected[k] for k in ("method", "train_dt", "beta")}, name, errors)
            assert 0 <= cell["by20"] <= cell["converged"] <= 30
            if any(cell[k] != expected[k] for k in ("by20", "converged")):
                differences.append(dict(actual=cell, archived=expected))
        compare(data, {k: reference[k] for k in ("common_beta", "fit_count")}, name, errors)
        candidates = sorted({c["beta"] for c in data["cells"]})
        selected = next(
            (
                b
                for b in candidates
                if all(
                    c["converged"] == 30
                    for c in data["cells"]
                    if c["method"] == "PhiBE" and c["beta"] >= b
                )
            ),
            None,
        )
        assert selected == data["common_beta"]
        if differences:
            raise AssertionError(f"Stability counts differ from the archived scan: {differences}")
        details.update(
            common_beta=data["common_beta"],
            fits=data["fit_count"],
            convergence_count_differences=differences,
        )
    else:
        compare(data, reference, name, errors)
    if name == "smooth":
        assert data["solver_dense_error"] < 1e-12
        assert data["mesh_check"]["max_relative_mean_gap_difference"] < 1e-5
        rows = [r for r in data["sampling"] if r["n"] == 10000]
        assert min(rows, key=lambda r: r["mean_gap"])["dt"] == 0.3
        details.update(
            settings=len(data["sampling"]),
            trials_per_setting=data["trials"],
            gaps_at_dt_002=[r["mean_gap"] for r in data["sampling"] if r["dt"] == 0.02],
            unconverged_at_n2000_dt0001=data["sampling"][0]["unconverged_trials"],
        )
    elif name == "features":
        rows = data["rows"]
        flagged = [r for r in rows if not r["pi_converged"]]
        assert len(flagged) == 1 and flagged[0]["pi_updates"] == 20
        for r in rows:
            assert r["rank"] == r["features"]
        limits = {
            (r["kind"], r["method"]): r["galerkin"] for r in data["small_steps"] if r["dt"] == 1e-6
        }
        targets = {
            ("state", "PhiBE"): 0.0048,
            ("state", "BE"): 0.030,
            ("mixed", "BE"): 0.72,
            ("mixed+constant", "PhiBE"): 0.27,
            ("mixed+constant", "BE"): 0.32,
        }
        for key, target in targets.items():
            assert math.isclose(limits[key], target, rel_tol=0.02)
        details.update(
            cases=len(rows),
            shared_BE_dt_001_final_error=flagged[0]["pi_action_error_vs_native"],
            additional_fixed_policy_cases=len(data["small_steps"]),
        )
    elif name == "lqr":
        pi = data["policy_iteration"]
        best = min(pi["dt_sweep"], key=lambda r: r["methods"]["phibe"]["total"]["mean"])
        for row in pi["dt_sweep"] + pi["beta_sweep"]:
            assert (
                row["methods"]["phibe"]["total"]["mean"]
                < row["methods"]["bellman"]["total"]["mean"]
            )
        details.update(
            **data["run_profile"],
            best_phibe_dt=best["dt"],
            beta_points=len(pi["beta_sweep"]),
            dt_points=len(pi["dt_sweep"]),
        )
    elif name == "cartpole":
        assert data["max_iterations_used"] <= 4 and data["rollout_episodes"] == 13500
        for curve in data["occupancy"]:
            assert abs(np.trapezoid(curve["density"], curve["grid_rad"]) - 1) < 1e-12
        for group in data["aggregate"]:
            key = f"{group['method']}_rho_{group['ratio']}"
            means = []
            for seed in data["seed_ids"]:
                seed_dir = folder / f"seed_{seed}"
                with np.load(seed_dir / "rollout_metrics.npz") as arrays:
                    values = arrays[key]
                assert values.shape == (45, 7) and np.isfinite(values).all()
                means.append(values.mean(axis=0))
                with np.load(seed_dir / "occupancy.npz") as arrays:
                    assert abs(arrays[key + "_angle_seconds"].sum() - values[:5, 3].sum()) < 1e-8
            np.testing.assert_allclose(
                np.mean(means, axis=0), [group[k] for k in data["metric_fields"]]
            )
            np.testing.assert_allclose(
                np.std(means, axis=0, ddof=1),
                [group[k + "_seed_sd"] for k in data["metric_fields"]],
            )
        details.update(
            seeds=len(data["seed_ids"]),
            converged=data["converged_fits"],
            max_iterations=data["max_iterations_used"],
            rollouts=data["rollout_episodes"],
        )
    return dict(status="passed", max_abs_difference=max(errors, default=0.0), **details)
