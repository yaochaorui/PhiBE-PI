"""Preliminary CartPole convergence scan for the common discount parameter.

For each seed keep the initial state-action pairs fixed across all intervals.
Only fit convergence enters the selection rule. No deployment data are used.
"""

import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from cartpole_smooth import (
    METHODS,
    Config,
    backend,
    fit_policy,
    generate_dataset,
    write_json,
)
from cartpole_smooth_core import StateRBFBasis, failures

INTERVALS = (0.001215, 0.01215, 0.0243, 0.06075, 0.1215)
BETA0 = -math.log(0.975) / 0.1215
BETAS = (BETA0, 0.5, 1.0, 10 * BETA0, 5.0, 10.0, 20.0)


def generate_matched_dataset(source_data, cfg, lib):
    """Return baseline fit_policy fields at cfg.train_dt from fixed starts/actions.

    source_data is a mapping such as np.load('dataset.npz'). cfg must expose
    train_dt, integration_dt, and beta. Supplied arrays are not modified.
    Discounted quadrature is audit-only; learning retains instantaneous reward.
    """
    dt, h, beta = float(cfg.train_dt), float(cfg.integration_dt), float(cfg.beta)
    if not np.isfinite([dt, h, beta]).all() or dt <= 0 or h <= 0 or beta < 0:
        raise ValueError("Require finite positive durations and nonnegative beta")
    starts = np.array(source_data["states"], dtype=np.float64, order="C", copy=True)
    raw_actions = np.asarray(source_data["actions"])
    if (
        starts.ndim != 2
        or starts.shape[1] != 4
        or len(starts) == 0
        or raw_actions.shape != (len(starts),)
        or not np.isin(raw_actions, [0, 1, 2]).all()
        or failures(starts).any()
    ):
        raise ValueError("Require nonterminal n-by-4 states and n actions in {0,1,2}")
    actions = np.array(raw_actions, dtype=np.int32, order="C", copy=True)
    n = len(starts)
    nxt = np.empty_like(starts)
    elapsed = np.empty(n)
    rewards = np.empty(n)
    integral = np.empty(n)
    discounted = np.empty(n)
    done = np.empty(n, dtype=np.int32)
    lib.cp_generate_matched(
        starts, actions, n, dt, h, beta, nxt, elapsed, rewards, integral, discounted, done
    )
    result = dict(
        states=starts,
        actions=actions,
        next_states=nxt,
        elapsed=elapsed,
        rewards=rewards,
        dones=done,
        integrated_rewards=integral,
        discounted_rewards=discounted,
    )
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("Nonfinite generated transition field")
    if not (np.all(elapsed > 0) and np.all(elapsed <= dt * (1 + 1e-12))):
        raise AssertionError("Invalid first-exit elapsed time")
    return result


def scan_seed(seed, build):
    cfg = Config()
    lib = backend(build)
    basis = StateRBFBasis(width=cfg.rbf_width)
    source = generate_dataset(seed, cfg, lib)
    rows = []
    for dt in INTERVALS:
        matched = replace(cfg, train_dt=dt, gamma=math.exp(-BETA0 * dt))
        data = generate_matched_dataset(source, matched, lib)
        if dt == cfg.train_dt:
            for key in ("states", "actions", "next_states", "elapsed", "dones", "rewards"):
                np.testing.assert_array_equal(data[key], source[key])
        for beta in BETAS:
            cell = replace(matched, gamma=math.exp(-beta * dt))
            for method in METHODS:
                weights, diagnostics = fit_policy(data, method, cell, basis)
                if not np.isfinite(weights).all():
                    raise ArithmeticError(f"Nonfinite fit for {seed}, {method}, {dt}, {beta}")
                rows.append(
                    dict(
                        seed=seed,
                        method=method,
                        train_dt=dt,
                        beta=beta,
                        iterations=diagnostics["iterations"],
                        converged=diagnostics["converged"],
                    )
                )
    return rows


def run(output: Path, workers=2):
    cfg = Config()
    seeds = range(cfg.seed_start, cfg.seed_start + cfg.seeds)
    fits = []
    with tempfile.TemporaryDirectory(prefix="cartpole-scan-") as build:
        backend(build)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(scan_seed, seed, build) for seed in seeds]
            for i, job in enumerate(jobs, 1):
                fits.extend(job.result())
                print(f"Stability scan {i}/{len(seeds)} seeds", flush=True)
    cells = []
    for method in METHODS:
        for dt in INTERVALS:
            for beta in BETAS:
                group = [
                    f
                    for f in fits
                    if f["method"] == method and f["train_dt"] == dt and f["beta"] == beta
                ]
                assert [f["seed"] for f in group] == list(seeds)
                cells.append(
                    dict(
                        method=method,
                        train_dt=dt,
                        beta=beta,
                        converged=sum(f["converged"] for f in group),
                        by20=sum(f["converged"] and f["iterations"] <= 20 for f in group),
                    )
                )
    # Every PhiBE fit must converge at the candidate and at all larger grid values.
    common = next(
        (
            b
            for b in BETAS
            if all(
                c["converged"] == len(seeds)
                for c in cells
                if c["method"] == "PhiBE" and c["beta"] >= b
            )
        ),
        None,
    )
    write_json(output / "fits.json", fits)
    write_json(output / "results.json", dict(common_beta=common, fit_count=len(fits), cells=cells))
