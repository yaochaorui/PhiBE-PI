"""CartPole with beta=5, deterministic greedy deployment and five control rates."""

from __future__ import annotations

import concurrent.futures
import ctypes
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.linalg
from scipy.special import ndtr

from cartpole_smooth_core import StateRBFBasis, failures

ROOT = Path(__file__).resolve().parent
RATIOS = (1, 10, 20, 50, 100)
METHODS = ("BE", "PhiBE")
LIMIT = math.pi / 15
BANDWIDTH = 0.035
FIELDS = (
    "mean_reward_per_step",
    "mean_abs_angle",
    "mean_abs_position",
    "mean_survival_time",
    "failure_rate",
    "mean_horizon_reward",
    "mean_discounted_return",
)


@dataclass(frozen=True)
class Config:
    seeds: int = 30
    seed_start: int = 9000
    transitions: int = 8000
    evaluation_episodes: int = 45
    train_dt: float = 0.1215
    integration_dt: float = 0.001215
    horizon: float = 12.15
    gamma: float = math.exp(-5.0 * 0.1215)
    max_iterations: int = 200
    tolerance: float = 1e-5
    temperature: float = 200.0
    ridge: float = 0.1
    initial_radius: float = 0.2
    rbf_width: float = 1.0
    histogram_bins: int = 80
    histogram_episodes: int = 5

    @property
    def beta(self):
        return -math.log(self.gamma) / self.train_dt


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def backend(cache_dir):
    # The matched-transition translation unit includes the main simulator.
    source = ROOT / "_cartpole_dt_beta_data.cpp"
    target = Path(cache_dir) / ("cartpole.dylib" if sys.platform == "darwin" else "cartpole.so")
    if not target.exists():
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(target)],
            check=True,
        )
    lib = ctypes.CDLL(str(target))
    d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    ci, cd = ctypes.c_int, ctypes.c_double
    lib.cp_generate.argtypes = [d, i, ci, cd, cd, cd, d, d, d, d, d, d, i]
    lib.cp_generate.restype = None
    lib.cp_generate_matched.argtypes = [d, i, ci, cd, cd, cd, d, d, d, d, d, i]
    lib.cp_generate_matched.restype = None
    lib.cp_evaluate.argtypes = [d, ci, d, d, d, ci, cd, cd, cd, ci, i, ci, cd, ci, ci, d, d, d]
    lib.cp_evaluate.restype = None
    return lib


def generate_dataset(seed, cfg, lib):
    if (
        cfg.transitions < 1
        or not np.isfinite([cfg.initial_radius, cfg.train_dt, cfg.integration_dt]).all()
        or not 0 < cfg.initial_radius < math.pi / 15
        or cfg.train_dt <= 0
        or cfg.integration_dt <= 0
    ):
        raise ValueError(
            "Need positive transitions/times and initial radius strictly inside failure bounds"
        )
    rng = np.random.default_rng(seed)
    resets = np.ascontiguousarray(
        rng.uniform(-cfg.initial_radius, cfg.initial_radius, (cfg.transitions, 4))
    )
    actions = rng.integers(0, 3, size=cfg.transitions, dtype=np.int32)
    states = np.empty_like(resets)
    nxt = np.empty_like(resets)
    elapsed = np.empty(cfg.transitions)
    rewards = np.empty(cfg.transitions)
    integral = np.empty(cfg.transitions)
    discounted = np.empty(cfg.transitions)
    done = np.empty(cfg.transitions, dtype=np.int32)
    lib.cp_generate(
        resets,
        actions,
        cfg.transitions,
        cfg.train_dt,
        cfg.integration_dt,
        cfg.beta,
        states,
        nxt,
        elapsed,
        rewards,
        integral,
        discounted,
        done,
    )
    assert np.isfinite(nxt).all() and not failures(states).any()
    assert np.all(elapsed > 0) and np.all(elapsed <= cfg.train_dt * (1 + 1e-12))
    return dict(
        states=states,
        actions=actions,
        next_states=nxt,
        elapsed=elapsed,
        rewards=rewards,
        dones=done,
        integrated_rewards=integral,
        discounted_rewards=discounted,
        reset_candidates=resets,
    )


def softmax(z):
    q = np.exp(z - np.max(z, axis=1, keepdims=True))
    return q / q.sum(axis=1, keepdims=True)


def fit_policy(data, method, cfg, basis=None):
    """Time-weighted LSTD, with an absorbing value-secant terminal closure.

    Fine-grid integrated rewards are audit-only. Learning uses r(s), stopped
    elapsed time, endpoints, and flags, not hidden intermediate states.
    """
    basis = basis or StateRBFBasis(width=cfg.rbf_width)
    s, sp, a = data["states"], data["next_states"], data["actions"]
    b = basis.transform(s)
    bn = basis.transform(sp)
    n, m = b.shape
    phi = np.zeros((n, 3 * m))
    phi.reshape(n, 3, m)[np.arange(n), a, :] = b
    tau = data["elapsed"]
    weight = tau / cfg.train_dt
    terminal = data["dones"].astype(bool)
    drift = (sp - s) / tau[:, None]
    directional = np.einsum("nmd,nd->nm", basis.gradient(s), drift)
    if method == "BE":
        target = (
            data["rewards"] * (-np.expm1(-cfg.beta * tau)) / (-math.expm1(-cfg.beta * cfg.train_dt))
        )
    elif method == "PhiBE":
        target = data["rewards"]
    else:
        raise ValueError(method)
    rhs = phi.T @ (weight * target) / n
    w = np.zeros((3, m))
    history = []
    eye = np.eye(3 * m) * cfg.ridge / n
    for iteration in range(1, cfg.max_iterations + 1):
        if method == "BE":
            pi = softmax((bn @ w.T) / cfg.temperature)
            nextphi = (pi[:, :, None] * bn[:, None, :]).reshape(n, -1)
            residual = weight[:, None] * (
                phi - (np.exp(-cfg.beta * tau) * (~terminal))[:, None] * nextphi
            )
        else:
            pi = softmax(cfg.beta * (b @ w.T) / cfg.temperature)
            dpi = cfg.beta * (directional @ w.T) / cfg.temperature
            dpi = pi * (dpi - (pi * dpi).sum(axis=1, keepdims=True))
            generator = (
                pi[:, :, None] * directional[:, None, :] + dpi[:, :, None] * b[:, None, :]
            ).reshape(n, -1)
            residual = weight[:, None] * (cfg.beta * phi - generator)
            # Compute weighted terminal V/tau directly, without dividing by
            # potentially tiny tau. Cemetery V=0, not a zero physical state.
            residual[terminal] = (
                cfg.beta * weight[terminal, None] * phi[terminal]
                + (pi[terminal, :, None] * b[terminal, None, :]).reshape(-1, 3 * m) / cfg.train_dt
            )
        system = phi.T @ residual / n + eye
        new = scipy.linalg.solve(system, rhs, assume_a="gen", check_finite=True).reshape(3, m)
        error = float(np.linalg.norm(new - w))
        w = new
        history.append(
            dict(
                iteration=iteration,
                weight_change=error,
                weight_norm=float(np.linalg.norm(w)),
                linear_residual=float(np.linalg.norm(system @ w.ravel() - rhs)),
            )
        )
        if error <= cfg.tolerance:
            break
    diagnostics = dict(
        method=method,
        iterations=len(history),
        converged=history[-1]["weight_change"] <= cfg.tolerance,
        history=history,
        condition_number=float(np.linalg.cond(system)),
        terminal_fraction=float(terminal.mean()),
        elapsed_quantiles=np.quantile(tau, [0, 0.01, 0.1, 0.5, 0.9, 1]).tolist(),
        action_counts=np.bincount(a, minlength=3).tolist(),
        state_features=m,
        weights=3 * m,
    )
    return w, diagnostics


def stride(interval, h):
    value = interval / h
    count = int(round(value))
    if count < 1 or not math.isclose(value, count, rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"Interval {interval} must be an integer multiple of h={h}")
    return count


def evaluate(weights, initial, control_dt, logging_dts, cfg, lib, basis=None):
    basis = basis or StateRBFBasis(width=cfg.rbf_width)
    initial = np.ascontiguousarray(initial, dtype=float)
    weights = np.ascontiguousarray(weights, dtype=float)
    if weights.shape != (3, basis.n_features) or not np.isfinite(weights).all():
        raise ValueError("Invalid policy weights")
    if initial.ndim != 2 or initial.shape[1] != 4 or failures(initial).any():
        raise ValueError("Invalid initial states")
    stride(cfg.horizon, cfg.integration_dt)
    logs = np.array([stride(t, cfg.integration_dt) for t in logging_dts], dtype=np.int32)
    out = np.empty((len(initial), len(logs), len(FIELDS)))
    ah = np.empty(cfg.histogram_bins)
    xh = np.empty_like(ah)
    lib.cp_evaluate(
        initial,
        len(initial),
        weights,
        np.ascontiguousarray(basis.centers / basis.scales),
        np.ascontiguousarray(basis.scales),
        basis.n_features,
        basis.width,
        cfg.horizon,
        cfg.integration_dt,
        stride(control_dt, cfg.integration_dt),
        logs,
        len(logs),
        cfg.beta,
        cfg.histogram_bins,
        min(cfg.histogram_episodes, len(initial)),
        out,
        ah,
        xh,
    )
    assert np.isfinite(out).all()
    return out, ah, xh


def reflected_density(seconds, limit=LIMIT, bandwidth=BANDWIDTH):
    """Reflect the bin-midpoint Gaussian mixture at both finite endpoints.

    Infinite image sum is truncated beyond eight bandwidths (plus two image
    periods). Analytic Gaussian CDF normalization and final displayed-grid
    trapezoid normalization are recorded independently.
    """
    seconds = np.asarray(seconds, dtype=float)
    if (
        seconds.shape != (80,)
        or not np.isfinite(seconds).all()
        or np.any(seconds < 0)
        or seconds.sum() <= 0
    ):
        raise ValueError("Need positive occupied-time mass on the 80-bin physical domain")
    edges = np.linspace(0, limit, len(seconds) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    mass = seconds / seconds.sum()
    grid = np.linspace(0, limit, 2001)
    density = np.zeros_like(grid)
    images = int(np.ceil(8 * bandwidth / (2 * limit))) + 2
    analytic_mass = 0.0
    for k in range(-images, images + 1):
        shift = 2 * k * limit
        for sign in (-1, 1):
            offsets = sign * centers + shift
            z = (grid[:, None] + offsets[None, :]) / bandwidth
            density += (np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * bandwidth)) @ mass
            analytic_mass += float(
                (ndtr((limit + offsets) / bandwidth) - ndtr(offsets / bandwidth)) @ mass
            )
    assert abs(analytic_mass - 1) < 1e-12
    density /= analytic_mass
    grid_before = float(np.trapezoid(density, grid))
    density /= grid_before
    integral = float(np.trapezoid(density, grid))
    assert abs(integral - 1) < 1e-12
    return dict(
        bin_edges_rad=edges.tolist(),
        bin_centers_rad=centers.tolist(),
        pooled_occupied_seconds=seconds.tolist(),
        occupied_seconds_total=float(seconds.sum()),
        probability_mass=mass.tolist(),
        support_rad=[0, limit],
        bandwidth_rad=bandwidth,
        image_periods_each_direction=images,
        grid_rad=grid.tolist(),
        density=density.tolist(),
        analytic_mass_before_normalization=analytic_mass,
        grid_integral_before_final_normalization=grid_before,
        grid_integral=integral,
        normalization_description="Normalize pooled occupied seconds to probability mass; reflect Gaussian bin-midpoint mixture at both endpoints; divide by analytic truncated-image mass and displayed-grid trapezoid mass.",
        approximation="80-bin midpoint approximation; not a KDE refit from raw angles.",
    )


def run_seed(seed, cfg, output, build):
    """Generate the common training transitions, fit both critics, then evaluate."""
    folder = output / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    lib = backend(build)
    basis = StateRBFBasis(width=cfg.rbf_width)
    data = generate_dataset(seed, cfg, lib)
    initial = np.random.default_rng(seed + 1_000_000).uniform(
        -cfg.initial_radius, cfg.initial_radius, (cfg.evaluation_episodes, 4)
    )
    np.save(folder / "evaluation_initial_states.npy", initial)
    rows, fits, rollouts, occupancy = [], [], {}, {}
    for method in METHODS:
        weights, fit = fit_policy(data, method, cfg, basis)
        if not fit["converged"] or not np.isfinite(weights).all():
            raise ArithmeticError(f"Invalid {method} fit for seed {seed}")
        fits.append(fit)
        np.save(folder / f"{method}_weights.npy", weights)
        for ratio in RATIOS:
            interval = cfg.train_dt / ratio
            values, angles, positions = evaluate(
                weights, initial, interval, [interval], cfg, lib, basis
            )
            metrics = values[:, 0, :]
            key = f"{method}_rho_{ratio}"
            rollouts[key] = metrics
            exposure = metrics[: cfg.histogram_episodes, FIELDS.index("mean_survival_time")].sum()
            for name, hist in [("angle", angles), ("position", positions)]:
                if abs(hist.sum() - exposure) > 1e-8:
                    raise ArithmeticError(f"Occupancy time mismatch for {key}")
                occupancy[f"{key}_{name}_seconds"] = hist
            row = dict(seed=seed, method=method, ratio=ratio, control_dt=interval)
            row.update(zip(FIELDS, metrics.mean(axis=0).tolist()))
            rows.append(row)
    np.savez_compressed(folder / "rollout_metrics.npz", **rollouts)
    np.savez_compressed(folder / "occupancy.npz", **occupancy)
    write_json(folder / "result.json", dict(rows=rows, fits=fits))
    return rows, fits


def run(output: Path, workers=2):
    cfg = Config()
    output.mkdir(parents=True, exist_ok=True)
    seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.seeds))
    rows, fits = [], []
    with tempfile.TemporaryDirectory(prefix="cartpole-") as build:
        backend(build)  # Compile once before the seed workers start.
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run_seed, seed, cfg, output, build) for seed in seeds]
            for i, job in enumerate(jobs, 1):
                observations, diagnostics = job.result()
                rows.extend(observations)
                fits.extend(diagnostics)
                if i % 5 == 0:
                    print(f"CartPole {i}/{len(seeds)} seeds", flush=True)

    groups, densities = [], []
    for method in METHODS:
        for ratio in RATIOS:
            selected = [r for r in rows if r["method"] == method and r["ratio"] == ratio]
            assert [r["seed"] for r in selected] == seeds
            group = dict(method=method, ratio=ratio, seeds=len(selected))
            for field in FIELDS:
                values = np.array([r[field] for r in selected])
                group[field] = float(values.mean())
                group[field + "_seed_sd"] = float(values.std(ddof=1))
            groups.append(group)
            if ratio in (1, 100):
                histograms = []
                for seed in seeds:
                    with np.load(output / f"seed_{seed}" / "occupancy.npz") as h:
                        histograms.append(h[f"{method}_rho_{ratio}_angle_seconds"])
                curve = reflected_density(np.sum(histograms, axis=0))
                curve.update(method=method, ratio=ratio)
                densities.append(curve)
    write_json(
        output / "results.json",
        dict(
            config=asdict(cfg),
            seed_ids=seeds,
            aggregate=groups,
            occupancy=densities,
            fit_count=len(fits),
            converged_fits=sum(f["converged"] for f in fits),
            max_iterations_used=max(f["iterations"] for f in fits),
            rollout_episodes=len(rows) * cfg.evaluation_episodes,
            metric_fields=FIELDS,
        ),
    )
