"""Hard-greedy policy iteration with analytic optimum V*(x) = 2 + sin(x)."""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


def sample_actions(rng, n, epsilon):
    chunks, remaining = [], n
    while remaining:
        count = max(1024, 3 * remaining)
        radius = np.sqrt(rng.random(count))
        angle = 2 * np.pi * rng.random(count)
        x = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
        keep = rng.random(count) < (1 + epsilon * x[:, 0]) / (1 + abs(epsilon))
        accepted = x[keep][:remaining]
        chunks.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(chunks)


def rotation(x, u):
    return np.stack(
        (
            np.cos(x) * u[..., 0] - np.sin(x) * u[..., 1],
            np.sin(x) * u[..., 0] + np.cos(x) * u[..., 1],
        ),
        axis=-1,
    )


def features(x, a):
    return (2 + np.sin(x))[:, None] * np.column_stack(
        (np.cos(x) * a[:, 0] + np.sin(x) * a[:, 1], -np.sin(x) * a[:, 0] + np.cos(x) * a[:, 1])
    )


def reward(x, a, beta):
    return (
        beta * (2 + np.sin(x)) * (np.cos(x) * a[..., 0] + np.sin(x) * a[..., 1])
        - np.cos(x) * a[..., 0]
        + 0.5 * np.sin(x)
    )


def state_quadrature(order=320):
    z, w = leggauss(order)
    x = 4 * z
    w = w * np.exp(-1 / (16 - x * x))
    return x, w / w.sum()


def population(beta, dt, epsilon=0.6, order=320):
    x, w = state_quadrature(order)
    q, qp, qpp = 2 + np.sin(x), np.cos(x), -np.sin(x)
    g = float(w @ (q * q) / 4)
    # E[a a1]=e1/4; E[a]=epsilon*e1/4; E[a a1^2]=epsilon*e1/8.
    rotated_e1 = np.column_stack((np.cos(x), -np.sin(x)))
    h0 = w @ (q[:, None] * rotated_e1 * (qp / 4 + epsilon * qpp / 8)[:, None])
    h1 = w @ (q[:, None] * rotated_e1 * (epsilon * qpp / 16)[:, None])
    c = beta * g * np.array([1.0, 0.0]) - h0
    return g * np.eye(2), h0 + dt * h1, c


def pi_path(gram, h, c, beta, steps=20, initial=None):
    u = np.array([0.0, 1.0]) if initial is None else np.array(initial, dtype=float)
    path, condition = [u.copy()], []
    for _ in range(steps):
        matrix = beta * gram - np.outer(h, u)
        condition.append(float(np.linalg.cond(matrix)))
        theta = np.linalg.solve(matrix, c)
        if np.linalg.norm(theta) > 0:
            u = theta / np.linalg.norm(theta)
        path.append(u.copy())
    return np.asarray(path), condition


def sample_states(rng, n):
    parts, remaining = [], n
    while remaining:
        x = rng.uniform(-4, 4, max(1024, remaining * 2))
        accept = rng.random(len(x)) < np.exp(1 / 16 - 1 / (16 - x * x))
        chunk = x[accept][:remaining]
        parts.append(chunk)
        remaining -= len(chunk)
    return np.concatenate(parts)


def periodic_solve(beta, drift, forcing):
    """Batched central-difference resolvent on [-pi,pi), cyclic tridiagonal.

    Solve (beta - b*d/dx - .5*d2/dx2)v = f. The wrap-around is handled
    by a rank-two Woodbury update to a tridiagonal Thomas solve.
    Arrays have shape (number_of_policies, number_of_grid_points).
    """
    drift, forcing = np.atleast_2d(drift), np.atleast_2d(forcing)
    batch, size = drift.shape
    dx = 2 * np.pi / size
    lower = -0.5 / dx**2 + drift / (2 * dx)
    upper = -0.5 / dx**2 - drift / (2 * dx)
    assert np.max(lower) < 0 and np.max(upper) < 0
    diagonal = beta + 1 / dx**2
    cp = np.empty_like(drift)
    rhs = np.zeros((batch, size, 3))
    rhs[..., 0] = forcing
    rhs[:, 0, 1] = 1.0
    rhs[:, -1, 2] = 1.0
    cp[:, 0] = upper[:, 0] / diagonal
    rhs[:, 0] /= diagonal
    for j in range(1, size):
        denom = diagonal - lower[:, j] * cp[:, j - 1]
        cp[:, j] = upper[:, j] / denom
        rhs[:, j] = (rhs[:, j] - lower[:, j, None] * rhs[:, j - 1]) / denom[:, None]
    for j in range(size - 2, -1, -1):
        rhs[:, j] -= cp[:, j, None] * rhs[:, j + 1]
    alpha, omega = lower[:, 0], upper[:, -1]
    correction = np.zeros((batch, 2, 2))
    correction[:, 0, 0] = 1 + alpha * rhs[:, -1, 1]
    correction[:, 0, 1] = alpha * rhs[:, -1, 2]
    correction[:, 1, 0] = omega * rhs[:, 0, 1]
    correction[:, 1, 1] = 1 + omega * rhs[:, 0, 2]
    load = np.column_stack((alpha * rhs[:, -1, 0], omega * rhs[:, 0, 0]))
    coeff = np.linalg.solve(correction, load[..., None])[..., 0]
    answer = rhs[..., 0] - np.einsum("bnk,bk->bn", rhs[..., 1:], coeff)
    residual = (
        diagonal * answer
        + lower * np.roll(answer, 1, axis=1)
        + upper * np.roll(answer, -1, axis=1)
        - forcing
    )
    assert np.max(np.abs(residual)) < 2e-7
    return answer


def local_metrics(values, x):
    # Local target is uniform on [-1,1]; integrate the piecewise-linear PDE solution.
    z, weights = leggauss(160)
    sampled = np.array([np.interp(z, x, v) for v in np.atleast_2d(values)])
    return sampled @ (weights / 2), np.sqrt((sampled * sampled) @ (weights / 2))


def family_metrics(directions, beta, size=1024, chunk=160):
    """Evaluate the exact continuous-time performance gap via its resolvent.

    (beta-L^pi) (V*-V^pi) = beta*q(x)*(1-u1), V*=q(x).
    The equation avoids subtracting nearly identical numerical value functions.
    """
    directions = np.atleast_2d(directions)
    x = np.linspace(-np.pi, np.pi, size, endpoint=False)
    means, rms = [], []
    for start in range(0, len(directions), chunk):
        u = directions[start : start + chunk]
        drift = u[:, 0, None] * np.cos(x) - u[:, 1, None] * np.sin(x)
        # Equivalent to 1-u1, stable near u=e1.
        factor = 0.5 * ((u[:, 0] - 1) ** 2 + u[:, 1] ** 2)
        forcing = beta * factor[:, None] * (2 + np.sin(x))
        gaps = periodic_solve(beta, drift, forcing)
        mean, rm = local_metrics(gaps, x)
        means.extend(mean)
        rms.extend(rm)
    return np.asarray(means), np.asarray(rms)


def baselines(beta, size=2048):
    x = np.linspace(-np.pi, np.pi, size, endpoint=False)
    q = 2 + np.sin(x)
    myopic_vector = np.column_stack((beta * q * np.cos(x) - np.cos(x), beta * q * np.sin(x)))
    myopic = myopic_vector / np.linalg.norm(myopic_vector, axis=1)[:, None]
    policies = {
        "myopic": myopic,
        "zero_action": np.zeros((size, 2)),
        "optimal": np.column_stack((np.cos(x), np.sin(x))),
    }
    out = {}
    for name, a in policies.items():
        forcing = beta * q * (1 - np.cos(x) * a[:, 0] - np.sin(x) * a[:, 1])
        gap = periodic_solve(beta, a[:, 0], forcing)
        mean, rms = local_metrics(gap, x)
        direct = periodic_solve(beta, a[:, 0], reward(x, a, beta))
        out[name] = {
            "mean_gap": float(mean[0]),
            "rms_gap": float(rms[0]),
            "mean_return": float(2 - mean[0]),
            "direct_vs_gap_max_difference": float(np.max(np.abs(direct - (q - gap)))),
        }
    return out


def solver_validation():
    # Independent dense linear algebra reference for the cyclic solve.
    n, beta = 48, 2.0
    x = np.linspace(-np.pi, np.pi, n, endpoint=False)
    dx = 2 * np.pi / n
    drift, forcing = 0.7 * np.sin(x), 1 + np.cos(x)
    matrix = np.diag(np.full(n, beta + 1 / dx**2))
    for j in range(n):
        matrix[j, (j - 1) % n] = -0.5 / dx**2 + drift[j] / (2 * dx)
        matrix[j, (j + 1) % n] = -0.5 / dx**2 - drift[j] / (2 * dx)
    error = float(
        np.max(np.abs(periodic_solve(beta, drift, forcing)[0] - np.linalg.solve(matrix, forcing)))
    )
    assert error < 1e-12
    return error


def run(output: Path):
    trials, seed = 100, 20260927
    beta, epsilon, steps = 2.0, 0.6, 20
    dts = [0.0001, 0.001, 0.005, 0.02, 0.1, 0.3, 0.6, 1.0]
    ns = [2000, 10000, 50000]
    out = {
        "construction": "manufactured analytic optimum; scalar state, disk actions",
        "beta": beta,
        "epsilon": epsilon,
        "steps": steps,
        "trials": trials,
        "seed": seed,
        "ns": ns,
        "dts": dts,
        "solver_dense_error": solver_validation(),
        "baselines": baselines(beta),
        "population": [],
        "sampling": [],
    }
    pop_dirs, pop_paths = [], []
    for dt in [0.0] + dts:
        gg, hh, cc = population(beta, dt)
        path, cond = pi_path(gg, hh, cc, beta, steps)
        pop_dirs.append(path[-1])
        pop_paths.append(path)
        refined = population(beta, dt, order=640)
        qerr = max(float(np.max(np.abs(a - b))) for a, b in zip((gg, hh, cc), refined))
        assert qerr < 1e-8
        out["population"].append(
            {
                "dt": dt,
                "gram_scalar": float(gg[0, 0]),
                "h": hh.tolist(),
                "direction": path[-1].tolist(),
                "path": path.tolist(),
                "margin_lower_bound": float(beta * gg[0, 0] - np.linalg.norm(hh)),
                "max_condition_number": max(cond),
                "quadrature_error": qerr,
            }
        )
    pg, pr = family_metrics(pop_dirs, beta, size=2048)
    for row, gap, rms in zip(out["population"], pg, pr):
        row.update(mean_gap=float(gap), rms_gap=float(rms), mean_return=float(2 - gap))
    initial_gap = family_metrics([[0.0, 1.0]], beta, size=2048)
    out["baselines"]["initial"] = {
        "mean_gap": float(initial_gap[0][0]),
        "rms_gap": float(initial_gap[1][0]),
        "mean_return": float(2 - initial_gap[0][0]),
    }
    # Initialization robustness is checked without selecting the best initial policy.
    init_errors = []
    for angle in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        path, _ = pi_path(*population(beta, 0.0), beta, steps, [np.cos(angle), np.sin(angle)])
        init_errors.append(float(np.linalg.norm(path[-1] - [1.0, 0.0])))
    out["max_dt0_direction_error_72_initializations"] = max(init_errors)
    rng = np.random.default_rng(seed)
    targets = {}
    for dt in dts:
        target_gram, target_h, target_c = population(beta, dt)
        true_theta = np.linalg.solve(beta * target_gram - np.outer(target_h, [1.0, 0.0]), target_c)
        targets[dt] = (target_gram, true_theta)
    records, paths = [], []
    for trial in range(trials):
        x = sample_states(rng, max(ns))
        a = sample_actions(rng, max(ns), epsilon)
        normal = rng.normal(size=len(x))
        phi = features(x, a)
        rr = reward(x, a, beta)
        qp, qpp = np.cos(x), -np.sin(x)
        for n in ns:
            ph = phi[:n]
            gram = ph.T @ ph / n
            cc = ph.T @ rr[:n] / n
            aa, zz = a[:n, 0], normal[:n]
            h_base = ph.T @ (aa * qp[:n] + 0.5 * zz * zz * qpp[:n]) / n
            h_small = ph.T @ (zz * qp[:n]) / n
            h_cross = ph.T @ (aa * zz * qpp[:n]) / n
            h_large = ph.T @ (0.5 * aa * aa * qpp[:n]) / n
            for dt in dts:
                hh = h_base + h_small / np.sqrt(dt) + np.sqrt(dt) * h_cross + dt * h_large
                path, conditions = pi_path(gram, hh, cc, beta, steps)
                target_gram, true_theta = targets[dt]
                fixed = np.array([1.0, 0.0])
                estimated = np.linalg.solve(beta * gram - np.outer(hh, fixed), cc)
                record = {
                    "trial": trial,
                    "n": n,
                    "dt": dt,
                    "direction": path[-1].tolist(),
                    "max_condition_number": max(conditions),
                    "pe_l2_error": float(
                        np.sqrt(target_gram[0, 0]) * np.linalg.norm(estimated - true_theta)
                    ),
                    "last_update_norm": float(np.linalg.norm(path[-1] - path[-2])),
                }
                records.append(record)
                if n == 10000 and dt == 0.02:
                    paths.append(path)
        if (trial + 1) % 20 == 0:
            print(f"Finished {trial + 1}/{trials} training batches", flush=True)
    directions = np.array([r["direction"] for r in records])
    mean, rms = family_metrics(directions, beta, size=1024)
    for r, gap, rm in zip(records, mean, rms):
        r.update(mean_gap=float(gap), rms_gap=float(rm))
    # Repeat PDE evaluation on a finer mesh for a representative subset, including outliers.
    check_ids = sorted(
        set(list(range(0, len(records), max(1, len(records) // 36))) + [int(np.argmax(mean))])
    )
    fine, fine_rms = family_metrics(directions[check_ids], beta, size=2048)
    out["mesh_check"] = {
        "max_mean_gap_difference_1024_2048": float(np.max(abs(fine - mean[check_ids]))),
        "max_rms_gap_difference_1024_2048": float(np.max(abs(fine_rms - rms[check_ids]))),
        "max_relative_mean_gap_difference": float(
            np.max(abs(fine - mean[check_ids]) / np.maximum(fine, 1e-15))
        ),
        "checked_policies": len(check_ids),
    }
    out["baseline_mesh_check"] = baselines(beta, size=4096)
    for n in ns:
        for dt in dts:
            rows = [r for r in records if r["n"] == n and r["dt"] == dt]
            gaps = np.array([r["mean_gap"] for r in rows])
            out["sampling"].append(
                {
                    "n": n,
                    "dt": dt,
                    "mean_return": float(2 - gaps.mean()),
                    "mean_gap": float(gaps.mean()),
                    "gap_std": float(gaps.std(ddof=1)),
                    "gap_se": float(gaps.std(ddof=1) / np.sqrt(len(gaps))),
                    "gap_median": float(np.median(gaps)),
                    "gap_p90": float(np.quantile(gaps, 0.9)),
                    "mean_rms_gap": float(np.mean([r["rms_gap"] for r in rows])),
                    "fraction_better_than_myopic": float(
                        np.mean(gaps < out["baselines"]["myopic"]["mean_gap"])
                    ),
                    "pe_l2_rmse": float(np.sqrt(np.mean([r["pe_l2_error"] ** 2 for r in rows]))),
                    "unconverged_trials": sum(r["last_update_norm"] > 1e-7 for r in rows),
                    "maximum_condition_number": max(r["max_condition_number"] for r in rows),
                }
            )
    path_gaps, _ = family_metrics(np.array(paths).reshape(-1, 2), beta, size=1024)
    out["iteration_mean_gaps"] = path_gaps.reshape(trials, steps + 1).mean(axis=0).tolist()
    pop_iter, _ = family_metrics(pop_paths[0], beta, size=2048)
    out["population_iteration_gaps_dt0"] = pop_iter.tolist()
    out["learned_policy"] = {
        "n": 10000,
        "dt": 0.02,
        "trials": [
            {key: r[key] for key in ("trial", "direction", "mean_gap")}
            for r in records
            if r["n"] == 10000 and r["dt"] == 0.02
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    (output / "trials.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
