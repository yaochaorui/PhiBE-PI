"""Scalar LQR. Only the two policy-iteration sweeps used in the article."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class LQRConfig:
    A: float = 0.4
    B: float = 1.0
    sigma: float = 1.0
    q: float = 1.0
    r: float = 1.0
    state_radius: float = 2.0
    action_radius: float = 2.0
    initial_gain: float = 1.5
    pi_steps: int = 12


@dataclass
class BatchStats:
    dt: float
    gram: np.ndarray
    drift_channel: np.ndarray
    mean_feature: np.ndarray
    next_square_channel: np.ndarray


@dataclass(frozen=True)
class RunProfile:
    pi_trials: int = 200
    pi_n: int = 2_000_000


def exact_step_coefficients(
    A: float, B: float, dt: float
) -> tuple[float, float, float, float, float]:
    """Return F, G, A_bar, B_bar, and the normalized noise variance C_A."""
    if dt <= 0:
        raise ValueError("dt must be positive")
    if abs(A) < 1e-14:
        F = 1.0
        G = B * dt
        A_bar = 0.0
        B_bar = B
        C_A = 1.0
    else:
        F = math.exp(A * dt)
        A_bar = math.expm1(A * dt) / dt
        G = B * math.expm1(A * dt) / A
        B_bar = G / dt
        C_A = math.expm1(2.0 * A * dt) / (2.0 * A * dt)
    return F, G, A_bar, B_bar, C_A


def feature_matrix(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            np.ones_like(states),
            states * states,
            states * actions,
            actions * actions,
        )
    )


def policy_direction(gain: float) -> np.ndarray:
    """Phi^{pi_K}(s) = e_0 + s^2 d_K and d_s Phi^{pi_K}=2s d_K."""
    return np.array([0.0, 1.0, -gain, gain * gain], dtype=float)


def reward_weights(cfg: LQRConfig) -> np.ndarray:
    return np.array([0.0, -cfg.q, 0.0, -cfg.r], dtype=float)


def sample_batch_stats(
    cfg: LQRConfig,
    dt: float,
    n: int,
    rng: np.random.Generator,
    chunk_size: int = 250_000,
) -> BatchStats:
    """Generate one exact one-step batch and retain its sufficient statistics."""
    _, _, A_bar, B_bar, C_A = exact_step_coefficients(cfg.A, cfg.B, dt)
    gram = np.zeros((4, 4), dtype=float)
    drift_channel = np.zeros(4, dtype=float)
    mean_feature = np.zeros(4, dtype=float)
    next_square_channel = np.zeros(4, dtype=float)
    remaining = n

    while remaining:
        size = min(chunk_size, remaining)
        states = rng.uniform(-cfg.state_radius, cfg.state_radius, size=size)
        actions = rng.uniform(-cfg.action_radius, cfg.action_radius, size=size)
        noise = rng.standard_normal(size=size)
        velocity = A_bar * states + B_bar * actions + cfg.sigma * math.sqrt(C_A / dt) * noise
        next_states = states + dt * velocity
        features = feature_matrix(states, actions)

        gram += features.T @ features
        drift_channel += features.T @ (2.0 * states * velocity)
        mean_feature += np.sum(features, axis=0)
        next_square_channel += features.T @ (next_states * next_states)
        remaining -= size

    inv_n = 1.0 / n
    return BatchStats(
        dt=dt,
        gram=gram * inv_n,
        drift_channel=drift_channel * inv_n,
        mean_feature=mean_feature * inv_n,
        next_square_channel=next_square_channel * inv_n,
    )


def stable_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        raise np.linalg.LinAlgError("non-finite Galerkin system")
    condition = np.linalg.cond(matrix)
    if not np.isfinite(condition) or condition > 1e13:
        raise np.linalg.LinAlgError(f"ill-conditioned Galerkin system: {condition:.3e}")
    return np.linalg.solve(matrix, rhs)


def empirical_phibe_theta(
    stats: BatchStats, cfg: LQRConfig, beta: float, gain: float
) -> np.ndarray:
    """First-order PhiBE-Q: beta Phi - (Delta s/dt) d_s Phi^pi."""
    direction = policy_direction(gain)
    matrix = beta * stats.gram - np.outer(stats.drift_channel, direction)
    rhs = stats.gram @ reward_weights(cfg)
    return stable_solve(matrix, rhs)


def empirical_bellman_theta(
    stats: BatchStats, cfg: LQRConfig, beta: float, gain: float
) -> np.ndarray:
    gamma = math.exp(-beta * stats.dt)
    direction = policy_direction(gain)
    e0 = np.array([1.0, 0.0, 0.0, 0.0])
    successor_cross = np.outer(stats.mean_feature, e0) + np.outer(
        stats.next_square_channel, direction
    )
    matrix = (stats.gram - gamma * successor_cross) / stats.dt
    rhs = stats.gram @ reward_weights(cfg)
    return stable_solve(matrix, rhs)


def greedy_gain(theta: np.ndarray) -> float:
    denominator = 2.0 * theta[3]
    if not np.isfinite(denominator) or abs(denominator) < 1e-10:
        raise np.linalg.LinAlgError("greedy action has no quadratic margin")
    gain = theta[2] / denominator
    if not np.isfinite(gain) or abs(gain) > 1e4:
        raise np.linalg.LinAlgError("greedy gain is non-finite or explosive")
    return float(gain)


def empirical_policy_iteration(
    stats: BatchStats,
    cfg: LQRConfig,
    beta: float,
    method: str,
) -> float:
    gain = cfg.initial_gain
    for _ in range(cfg.pi_steps):
        if method == "phibe":
            theta = empirical_phibe_theta(stats, cfg, beta, gain)
        elif method == "bellman":
            theta = empirical_bellman_theta(stats, cfg, beta, gain)
        else:
            raise ValueError(f"unknown method: {method}")
        next_gain = greedy_gain(theta)
        if abs(next_gain - gain) <= 1e-10 * (1.0 + abs(gain)):
            return next_gain
        gain = next_gain
    return gain


def continuous_optimal_gain(cfg: LQRConfig, beta: float) -> float:
    linear = 2.0 * cfg.A - beta
    p_cost = (linear + math.sqrt(linear * linear + 4.0 * cfg.B * cfg.B * cfg.q / cfg.r)) / (
        2.0 * cfg.B * cfg.B / cfg.r
    )
    return cfg.B * p_cost / cfg.r


def phibe_surrogate_optimal_gain(cfg: LQRConfig, dt: float, beta: float) -> float:
    _, _, A_bar, B_bar, _ = exact_step_coefficients(cfg.A, cfg.B, dt)
    linear = 2.0 * A_bar - beta
    p_cost = (linear + math.sqrt(linear * linear + 4.0 * B_bar * B_bar * cfg.q / cfg.r)) / (
        2.0 * B_bar * B_bar / cfg.r
    )
    return B_bar * p_cost / cfg.r


def bellman_surrogate_optimal_gain(cfg: LQRConfig, dt: float, beta: float) -> float:
    F, G, _, _, _ = exact_step_coefficients(cfg.A, cfg.B, dt)
    gamma = math.exp(-beta * dt)
    qd = dt * cfg.q
    rd = dt * cfg.r
    quadratic = gamma * G * G
    linear = rd * (1.0 - gamma * F * F) - qd * gamma * G * G
    constant = -qd * rd
    if abs(quadratic) < 1e-14:
        p_cost = -constant / linear
    else:
        discriminant = max(0.0, linear * linear - 4.0 * quadratic * constant)
        p_cost = (-linear + math.sqrt(discriminant)) / (2.0 * quadratic)
    return gamma * G * F * p_cost / (rd + gamma * G * G * p_cost)


def summarize(values: Iterable[float]) -> dict[str, float | int]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if array.size == 0:
        return {"mean": float("nan"), "se": float("nan"), "count": 0}
    return {
        "mean": float(np.mean(array)),
        "se": float(np.std(array, ddof=1) / math.sqrt(array.size)) if array.size > 1 else 0.0,
        "count": int(array.size),
    }


def child_rng(seed: int, *indices: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *indices]))


def pi_beta_experiments(
    cfg: LQRConfig,
    profile: RunProfile,
    seed: int,
) -> tuple[float, list[dict]]:
    beta_dt = 1.0
    beta_grid = np.geomspace(0.1, 5.0, 15)
    beta_stats = [
        sample_batch_stats(
            cfg,
            beta_dt,
            profile.pi_n,
            child_rng(seed, 40, trial),
        )
        for trial in range(profile.pi_trials)
    ]
    beta_results = []
    for beta_value in beta_grid:
        ct_gain = continuous_optimal_gain(cfg, float(beta_value))
        row = {"beta": float(beta_value), "continuous_gain": ct_gain, "methods": {}}
        for method in ("phibe", "bellman"):
            surrogate_gain = (
                phibe_surrogate_optimal_gain(cfg, beta_dt, float(beta_value))
                if method == "phibe"
                else bellman_surrogate_optimal_gain(cfg, beta_dt, float(beta_value))
            )
            learned = []
            for stats in beta_stats:
                try:
                    learned.append(
                        empirical_policy_iteration(stats, cfg, float(beta_value), method)
                    )
                except np.linalg.LinAlgError:
                    learned.append(float("nan"))
            row["methods"][method] = {
                "surrogate_gain": surrogate_gain,
                "total": summarize(abs(value - ct_gain) for value in learned),
                "statistical": summarize(abs(value - surrogate_gain) for value in learned),
                "floor": abs(surrogate_gain - ct_gain),
            }
        beta_results.append(row)
        print(f"PI beta {beta_value:.4g}: done", flush=True)
    return beta_dt, beta_results


def pi_experiments(cfg: LQRConfig, profile: RunProfile, seed: int) -> dict:
    fixed_beta = 0.5
    dt_grid = np.geomspace(0.02, 1.0, 11)
    beta_dt, beta_results = pi_beta_experiments(cfg, profile, seed)

    dt_results = []
    for dt_index, dt in enumerate(dt_grid):
        ct_gain = continuous_optimal_gain(cfg, fixed_beta)
        trial_stats = [
            sample_batch_stats(
                cfg,
                float(dt),
                profile.pi_n,
                child_rng(seed, 50, dt_index, trial),
            )
            for trial in range(profile.pi_trials)
        ]
        row = {"dt": float(dt), "continuous_gain": ct_gain, "methods": {}}
        for method in ("phibe", "bellman"):
            surrogate_gain = (
                phibe_surrogate_optimal_gain(cfg, float(dt), fixed_beta)
                if method == "phibe"
                else bellman_surrogate_optimal_gain(cfg, float(dt), fixed_beta)
            )
            learned = []
            for stats in trial_stats:
                try:
                    learned.append(empirical_policy_iteration(stats, cfg, fixed_beta, method))
                except np.linalg.LinAlgError:
                    learned.append(float("nan"))
            row["methods"][method] = {
                "surrogate_gain": surrogate_gain,
                "total": summarize(abs(value - ct_gain) for value in learned),
                "statistical": summarize(abs(value - surrogate_gain) for value in learned),
                "floor": abs(surrogate_gain - ct_gain),
            }
        dt_results.append(row)
        print(f"PI dt {dt:.4g}: done", flush=True)

    return {
        "beta_sweep_dt": beta_dt,
        "beta_sweep": beta_results,
        "dt_sweep_beta": fixed_beta,
        "dt_sweep": dt_results,
    }


def run(output: Path) -> None:
    cfg, profile, seed = LQRConfig(), RunProfile(), 20260816
    pi = pi_experiments(cfg, profile, seed)
    for row in pi["beta_sweep"] + pi["dt_sweep"]:
        for method in row["methods"].values():
            for field in ("total", "statistical"):
                if method[field]["count"] != profile.pi_trials:
                    raise ArithmeticError(f"Missing Monte Carlo trials in {row}")
    data = dict(
        seed=seed,
        lqr=asdict(cfg),
        run_profile=asdict(profile),
        hessian_term=False,
        policy_iteration=pi,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
