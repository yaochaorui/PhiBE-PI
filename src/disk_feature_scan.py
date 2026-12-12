"""Population Galerkin evaluation and hard-greedy PI for the unit disk.

The action, state and mixed cases correspond to Coarse g, Coarse c and Shared.
The factors 1 and 0.5 multiply the fine and coarse grid spacings, respectively.
Both give a bump width of pi/8. The shared direction uses 2*a2 at 45 degrees.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

import quadrature as base

BETA = 2.0
assert base.BETA == BETA
STEPS = 20
METHODS = ("PhiBE", "BE")
DTS = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005)
FINE, WIDTH, COARSE_WIDTH = 16, 1.0, 0.5
RANK_TOL = 1e-7
CFG = dict(
    panels=32,
    state_order=32,
    radial_order=16,
    angular_points=64,
    period=1024,
    qmax=128,
    performance_grid=4096,
)


def v0(x):
    return 2 + np.sin(x)


def reward_parts(x):
    """r(x,a) = R0 + R1 a1 + R2 a2."""
    return np.stack((0.5 * np.sin(x), (BETA * v0(x) - 1) * np.cos(x), BETA * v0(x) * np.sin(x)), -1)


def reward(x, a1, a2):
    r = reward_parts(x)
    return r[..., 0] + r[..., 1] * a1 + r[..., 2] * a2


def disk_rule(radial, angular):
    rad, wr = leggauss(radial)
    rad, wr = (rad + 1) / 2, wr * (rad + 1) / 2
    ang = 2 * np.pi * np.arange(angular) / angular
    a = np.stack(
        (np.multiply.outer(rad, np.cos(ang)).ravel(), np.multiply.outer(rad, np.sin(ang)).ravel()),
        -1,
    )
    w = np.repeat(wr, angular) * (1 + 0.6 * a[:, 0])
    return a, w / w.sum()


def performance(action, x):
    """J*-J(pi), rho = uniform[-1,1]; (beta - a1 D - D2/2) u = beta v0 (1 - a.pi*)."""
    forcing = BETA * v0(x) * (1 - action[:, 0] * np.cos(x) - action[:, 1] * np.sin(x))
    gap = base.periodic_value(action[:, 0], forcing)
    z, w = leggauss(160)
    return float(np.interp(z, x, gap) @ (w / 2))


class Fixed:
    """Analytic unit-disk policies with two state derivatives."""

    def __init__(self, kind):
        self.kind = kind

    def __call__(self, x, derivatives=False):
        c, s = np.cos(x), np.sin(x)
        a = np.stack((c, s), -1) if self.kind == "optimal" else np.stack((-s, c), -1)
        if not derivatives:
            return a
        ap = np.stack((-s, c), -1) if self.kind == "optimal" else np.stack((-c, -s), -1)
        return a, ap, -a


# ------------------------------------------------------ exact (feature-free) critics
class Native:
    """Exact policy evaluation on a Fourier collocation grid; stores g = V* - V^pi."""

    def __init__(self, method, dt, size=128):
        self.method, self.dt, self.size = method, dt, size
        self.gamma = math.exp(-BETA * dt)
        self.x = base.grid(size)
        self.k = np.fft.fftfreq(size, 1 / size)
        eye = np.fft.fft(np.eye(size), axis=0)
        self.d1 = np.fft.ifft(1j * self.k[:, None] * eye, axis=0).real
        self.d2 = np.fft.ifft(-(self.k[:, None] ** 2) * eye, axis=0).real

    def evaluate(self, a):
        x, k, dt = self.x, self.k, self.dt
        a1 = a[:, 0]
        shortfall = (
            BETA * v0(x) * (1 - a1 * np.cos(x) - a[:, 1] * np.sin(x))
        )  # beta V* - a1 V*' - V*''/2 - r
        if self.method == "PhiBE":
            matrix = (
                BETA * np.eye(self.size)
                - a1[:, None] * self.d1
                - 0.5 * (1 + dt * a1 * a1)[:, None] * self.d2
            )
            rhs = shortfall + 0.5 * dt * a1 * a1 * np.sin(x)
        else:
            phase = np.exp(1j * (x + dt * a1 + np.pi)[:, None] * k) * np.exp(-0.5 * dt * k * k)
            matrix = np.eye(self.size) - self.gamma * np.fft.fft(phase, axis=1).real / self.size
            rhs = (
                -2 * math.expm1(-BETA * dt)
                + np.sin(x)
                - np.exp(-(BETA + 0.5) * dt) * np.sin(x + dt * a1)
                - dt * reward(x, a1, a[:, 1])
            )
        gap = np.linalg.solve(matrix, rhs)
        assert np.max(abs(matrix @ gap - rhs)) < 1e-10
        return np.fft.fft(gap) / self.size

    def gap(self, coeff, x, order=0, heat=False):
        shape = np.shape(x)
        flat = np.ravel(x)
        c = coeff * (1j * self.k) ** order
        if heat:
            c = c * np.exp(-0.5 * self.dt * self.k * self.k)
        out = np.empty(len(flat))
        for start in range(0, len(flat), 8192):
            xx = flat[start : start + 8192]
            out[start : start + len(xx)] = (np.exp(1j * (xx[:, None] + np.pi) * self.k) @ c).real
        return out.reshape(shape)

    def q(self, coeff, x, a1, a2):
        dt = self.dt
        if self.method == "PhiBE":
            v1 = np.cos(x) - self.gap(coeff, x, 1)
            v2 = -np.sin(x) - self.gap(coeff, x, 2)
            return (reward(x, a1, a2) + a1 * v1 + 0.5 * (1 + dt * a1 * a1) * v2) / BETA
        y = x + dt * a1
        return dt * reward(x, a1, a2) + self.gamma * (
            2 + np.exp(-dt / 2) * np.sin(y) - self.gap(coeff, y, heat=True)
        )

    def greedy(self, coeff, x):
        """Maximiser on the unit circle (the critic is increasing along its action gradient)."""
        dt = self.dt
        r = reward_parts(x)
        if self.method == "PhiBE":
            p = r[:, 1] + np.cos(x) - self.gap(coeff, x, 1)
            v2 = -np.sin(x) - self.gap(coeff, x, 2)
            phi = np.arctan2(r[:, 2], p)
            for _ in range(60):
                c, s = np.cos(phi), np.sin(phi)
                first = -p * s + r[:, 2] * c - dt * v2 * c * s
                second = -p * c - r[:, 2] * s - dt * v2 * (c * c - s * s)
                assert np.max(second) < 0
                step = first / second
                phi = phi - step
                if np.max(abs(step)) < 1e-14:
                    break
        else:

            def slope(y, order):
                base_term = np.exp(-dt / 2) * (np.cos(y) if order == 1 else -np.sin(y))
                return base_term - self.gap(coeff, y, order, heat=True)

            phi = np.arctan2(r[:, 2], r[:, 1] + self.gamma * slope(x, 1))
            for _ in range(60):
                c, s = np.cos(phi), np.sin(phi)
                y = x + dt * c
                w1, w2 = slope(y, 1), slope(y, 2)
                first = -r[:, 1] * s + r[:, 2] * c - self.gamma * s * w1
                second = (
                    -r[:, 1] * c - r[:, 2] * s - self.gamma * c * w1 + self.gamma * dt * s * s * w2
                )
                assert np.max(second) < 0
                step = first / second
                phi = phi - step
                if np.max(abs(step)) < 1e-14:
                    break
        assert np.max(abs(step)) < 1e-11
        return np.stack((np.cos(phi), np.sin(phi)), -1)

    def exact_pi(self, start, steps=STEPS):
        a = start(self.x)
        for _ in range(steps):
            coeff = self.evaluate(a)
            new = self.greedy(coeff, self.x)
            change = float(np.max(abs(new - a)))
            a = new
        return coeff, change


# ------------------------------------------------------------------ features
class Bumps:
    """phi_f(x,a) = psi_f(x) (u_f0 + u_f1 a1 + u_f2 a2), psi periodic Gaussian bumps."""

    def __init__(self, centers, widths, directions, label):
        self.mu, self.sig, self.u, self.label = map(
            np.asarray, (centers, widths, directions, label)
        )
        self.size = len(self.mu)

    def state(self, x):
        d = np.asarray(x, float)[:, None] - self.mu
        c, s = np.cos(d), np.sin(d)
        e = np.exp((c - 1) / self.sig**2)
        p = (e, -s / self.sig**2 * e, (s * s / self.sig**4 - c / self.sig**2) * e)
        return tuple(q[:, :, None] * self.u for q in p)  # each (n, F, 3)


class PaperFeatures:
    """v0, v0 [O^T a]_1, v0 [O^T a]_2: reference basis (validation only)."""

    size = 3

    def state(self, x):
        x = np.asarray(x, float)
        q = (2 + np.sin(x), np.cos(x), -np.sin(x))
        c = (np.cos(x), -np.sin(x), -np.cos(x))
        s = (np.sin(x), np.cos(x), -np.sin(x))
        out = []
        for order in range(3):

            def product(f):  # derivative of q*f
                return sum(math.comb(order, j) * q[j] * f[order - j] for j in range(order + 1))

            qc, qs, zero = product(c), product(s), 0 * x
            out.append(
                np.stack(
                    (
                        np.stack((q[order], zero, zero), -1),
                        np.stack((zero, qc, qs), -1),
                        np.stack((zero, -qs, qc), -1),
                    ),
                    1,
                )
            )
        return tuple(out)


A1_MEAN = 0.15  # E[a1] under p_A = (1+0.6 a1)/pi
DIRECTIONS = {
    "state": np.array([1.0, 0.0, 0.0]),  # the constant: state-only functions
    "a1": np.array([-A1_MEAN, 1.0, 0.0]),  # a1 - E[a1]: orthogonal to the constant under p_A
    "a2": np.array([0.0, 0.0, 2.0]),  # a2, scaled to unit L2(p_A) norm
}


def feature_set(kind, coarse=None, angle=0.0, fine=None, width=None, coarse_width=None):
    """Three bump groups, one per direction in (1, a1, a2); `coarse` bumps on the named direction(s)."""
    fine = FINE if fine is None else fine
    width = WIDTH if width is None else width
    coarse_width = COARSE_WIDTH if coarse_width is None else coarse_width
    d = DIRECTIONS
    if kind == "state":
        groups = [(coarse, d["state"]), (fine, d["a1"]), (fine, d["a2"])]
    elif kind == "action":
        groups = [(fine, d["state"]), (coarse, d["a1"]), (coarse, d["a2"])]
    elif (
        kind == "mixed"
    ):  # the coarse direction is rotated from state-only (0) towards a2 (90 degrees)
        t = math.radians(angle)
        groups = [
            (coarse, math.cos(t) * d["state"] + math.sin(t) * d["a2"]),
            (fine, -math.sin(t) * d["state"] + math.cos(t) * d["a2"]),
            (fine, d["a1"]),
        ]
    else:
        raise ValueError(kind)
    mu, sig, u, label = [], [], [], []
    for g, (count, direction) in enumerate(groups):
        rough = (g > 0) if kind == "action" else (g == 0)
        mu.append(-np.pi + 2 * np.pi * np.arange(count) / count)
        sig.append(np.full(count, (coarse_width if rough else width) * 2 * np.pi / count))
        u.append(np.tile(direction, (count, 1)))
        label += [f"group{g}"] * count
    return Bumps(np.concatenate(mu), np.concatenate(sig), np.concatenate(u), label)


class Greedy:
    """Greedy policy a = g/|g| of a critic c + g.a, with two state derivatives."""

    def __init__(self, feat, theta):
        self.feat, self.theta = feat, theta

    def __call__(self, x, derivatives=False):
        s0, s1, s2 = self.feat.state(np.asarray(x, float))
        g, gp, gpp = [np.einsum("nfk,f->nk", s[:, :, 1:], self.theta) for s in (s0, s1, s2)]
        n = np.linalg.norm(g, axis=1)
        if np.min(n) <= 1e-13 * max(1.0, np.max(n)):
            raise ArithmeticError("greedy action is not unique")
        a = g / n[:, None]
        if not derivatives:
            return a
        n1 = np.sum(a * gp, 1)
        ap = (gp - a * n1[:, None]) / n[:, None]
        n2 = np.sum(ap * gp, 1) + np.sum(a * gpp, 1)
        app = (gpp - 2 * ap * n1[:, None] - a * n2[:, None]) / n[:, None]
        return a, ap, app


def composed(feat, policy, x):
    a, ap, app = policy(x, derivatives=True)
    s0, s1, s2 = feat.state(x)

    def dot(s, v):
        return np.einsum("nfk,nk->nf", s[:, :, 1:], v)

    return (
        s0[:, :, 0] + dot(s0, a),
        s1[:, :, 0] + dot(s1, a) + dot(s0, ap),
        s2[:, :, 0] + dot(s2, a) + 2 * dot(s1, ap) + dot(s0, app),
    )


# -------------------------------------------------------- population problem
class Population:
    def __init__(self, feat, cfg):
        self.feat, self.cfg = feat, cfg
        self.x, self.wx = base.state_rule(cfg["panels"], cfg["state_order"])
        self.a, self.wa = disk_rule(cfg["radial_order"], cfg["angular_points"])
        mono = np.c_[np.ones(len(self.a)), self.a]  # (1, a1, a2) on the disk nodes
        self.mono = mono
        self.moment = (mono * self.wa[:, None]).T @ mono  # E[(1,a1,a2)(1,a1,a2)^T]
        self.m = [(self.wa * self.a[:, 0] ** p) @ mono for p in (0, 1, 2)]  # E[a1^p (1,a1,a2)]
        chol = np.linalg.cholesky(self.moment)
        s0 = feat.state(self.x)[0]  # (nx, F, 3)
        sw = np.sqrt(self.wx)
        design = (sw[:, None, None] * np.einsum("nfk,kl->nlf", s0, chol)).reshape(-1, feat.size)
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        keep = s > RANK_TOL * s[0]
        self.rank = int(keep.sum())
        self.t = vt[keep].T / s[keep]  # orthonormal basis Psi = Phi t
        # sqrt(w_x) * coefficient functions of Psi in (1,a1,a2): (nx, rank, 3)
        self.pw = np.einsum(
            "nlr,lk->nrk", u[:, keep].reshape(len(self.x), 3, self.rank), np.linalg.inv(chol)
        )
        self.sw = sw
        self.rhs = np.einsum("n,nrk,kl,nl->r", sw, self.pw, self.moment, reward_parts(self.x))
        self.y = base.grid(cfg["period"])
        self.q = np.arange(-cfg["qmax"], cfg["qmax"] + 1)
        self.xmodes = np.exp(1j * np.multiply.outer(self.x, self.q)) * sw[:, None]
        self.modes = {}

    # exact critic handling on the tensor nodes (nx, na)
    def tensor(self, function):
        return function(self.x[:, None], self.a[None, :, 0], self.a[None, :, 1])

    def norm(self, values):
        return float(np.sqrt(self.wx @ (values * values) @ self.wa))

    def parts(self, values):
        state = values @ self.wa
        return float(np.sqrt(self.wx @ (state * state))), self.norm(values - state[:, None])

    def project(self, values):
        moments = (values * self.wa) @ self.mono  # (nx, 3)
        return np.einsum("n,nrk,nk->r", self.sw, self.pw, moments)

    def fitted(self, coordinates):
        coeff = np.einsum("nfk,f->nk", self.feat.state(self.x)[0], self.t @ coordinates)
        return coeff @ self.mono.T  # (nx, na)

    def be_modes(self, dt):
        if dt not in self.modes:
            amodes = (self.mono * self.wa[:, None]).T @ np.exp(
                1j * dt * np.multiply.outer(self.a[:, 0], self.q)
            )
            h = np.einsum("nq,nrk,kq->rq", self.xmodes, self.pw, amodes)
            self.modes[dt] = h * np.exp(-0.5 * dt * self.q * self.q)
        return self.modes[dt]

    def matrix(self, policy, method, dt):
        if method == "PhiBE":
            _, d1, d2 = composed(self.feat, policy, self.x)
            left1 = np.einsum("n,nrk,k->nr", self.sw, self.pw, self.m[1])
            left2 = np.einsum("n,nrk,k->nr", self.sw, self.pw, self.m[0] + dt * self.m[2])
            return (
                BETA * np.eye(self.rank) - left1.T @ (d1 @ self.t) - 0.5 * left2.T @ (d2 @ self.t)
            )
        comp = composed_values(self.feat, policy, self.y)
        coeff = np.fft.fft(comp, axis=0)[self.q % len(self.y)] / len(self.y)
        coeff = coeff * np.where(self.q % 2 == 0, 1.0, -1.0)[:, None]
        return (
            np.eye(self.rank) - math.exp(-BETA * dt) * (self.be_modes(dt) @ (coeff @ self.t)).real
        ) / dt

    def solve(self, policy, method, dt):
        matrix = self.matrix(policy, method, dt)
        singular = np.linalg.svd(matrix, compute_uv=False)
        return np.linalg.solve(matrix, self.rhs), float(singular[0] / singular[-1])

    def policy(self, coordinates):
        return Greedy(self.feat, self.t @ coordinates)


def composed_values(feat, policy, x):
    s0 = feat.state(x)[0]
    return s0[:, :, 0] + np.einsum("nfk,nk->nf", s0[:, :, 1:], policy(x))


# ------------------------------------------------------------------ one run
REFERENCES = {}


def reference(method, dt, cfg):
    key = (method, dt, cfg["performance_grid"])
    if key not in REFERENCES:
        native = Native(method, dt)
        zx, zw = base.rho_rule()
        px = base.grid(cfg["performance_grid"])
        star = native.evaluate(Fixed("optimal")(native.x))
        coeff, change = native.exact_pi(Fixed("initial"))
        x, _ = base.state_rule(cfg["panels"], cfg["state_order"])
        a, _ = disk_rule(cfg["radial_order"], cfg["angular_points"])
        REFERENCES[key] = dict(
            native=native,
            star=star,
            zx=zx,
            zw=zw,
            px=px,
            q=native.q(star, x[:, None], a[None, :, 0], a[None, :, 1]),
            greedy_star=native.greedy(star, zx),
            pi_policy=native.greedy(coeff, zx),
            pi_gap=performance(native.greedy(coeff, px), px),
            pi_change=change,
        )
    return REFERENCES[key]


def experiment(feat, cfg, dts, tags):
    pop = Population(feat, cfg)
    rows = []
    for dt in dts:
        for method in METHODS:
            ref = reference(method, dt, cfg)

            def dist(u, v):
                return float(np.sqrt(ref["zw"] @ np.sum((u - v) ** 2, 1)))

            q = ref["q"]
            q_state, q_action = pop.parts(q)
            row = dict(
                tags,
                features=feat.size,
                rank=pop.rank,
                dt=dt,
                method=method,
                q_l2=pop.norm(q),
                q_state_l2=q_state,
                q_action_l2=q_action,
                native_exact_pi_gap=ref["pi_gap"],
            )
            best = pop.project(q)
            error = pop.fitted(best) - q
            es, ea = pop.parts(error)
            row.update(
                best_l2=pop.norm(error),
                best_state_l2=es,
                best_action_l2=ea,
                projection_action_error=dist(pop.policy(best)(ref["zx"]), ref["greedy_star"]),
            )
            coordinates, condition = pop.solve(Fixed("optimal"), method, dt)
            error = pop.fitted(coordinates) - q
            es, ea = pop.parts(error)
            row.update(
                galerkin_l2=pop.norm(error),
                galerkin_state_l2=es,
                galerkin_action_l2=ea,
                galerkin_condition=condition,
                galerkin_action_error=dist(pop.policy(coordinates)(ref["zx"]), ref["greedy_star"]),
            )
            try:
                policy, previous, changes = Fixed("initial"), Fixed("initial")(pop.y), []
                for _ in range(STEPS):
                    coordinates, condition = pop.solve(policy, method, dt)
                    policy = pop.policy(coordinates)
                    current = policy(pop.y)
                    changes.append(float(np.max(abs(current - previous))))
                    previous = current
                    if changes[-1] < 1e-12:
                        break
                final = policy(ref["zx"])
                gap = performance(policy(ref["px"]), ref["px"])
                slope = np.linalg.norm(
                    np.einsum("nfk,f->nk", feat.state(ref["px"])[0][:, :, 1:], policy.theta), axis=1
                )
                row.update(
                    pi_converged=bool(changes[-1] < 1e-8),
                    pi_min_slope_ratio=float(slope.min() / slope.max()),
                )
                row.update(
                    pi_gap=gap,
                    pi_extra_loss=gap - ref["pi_gap"],
                    pi_action_error=dist(final, Fixed("optimal")(ref["zx"])),
                    pi_action_error_vs_native=dist(final, ref["pi_policy"]),
                    pi_updates=len(changes),
                    pi_last_change=changes[-1],
                )
            except (ArithmeticError, np.linalg.LinAlgError) as problem:
                row["pi_failed"] = str(problem)
            rows.append(row)
    return rows


# -------------------------------------------------------------- validation
def validate(cfg):
    checks = {}
    # (a) HJB identity of the analytic optimum and the performance solver at pi*
    x = base.grid(4096)
    checks["gap_at_optimal_policy"] = abs(performance(Fixed("optimal")(x), x))
    # (b) stored three-feature benchmark: dt = 0.01, three features
    pop = Population(PaperFeatures(), cfg)
    stored = {
        "PhiBE": (5.969528667334263e-4, 5.924188095784284e-4, 2.065550384901256e-8),
        "BE": (3.082505723079431e-3, None, 6.200728095173615e-8),
    }
    for method in METHODS:
        ref = reference(method, 0.01, cfg)
        q = ref["q"]
        coordinates, _ = pop.solve(Fixed("optimal"), method, 0.01)
        galerkin = pop.norm(pop.fitted(coordinates) - q)
        best = pop.norm(pop.fitted(pop.project(q)) - q)
        policy = Fixed("initial")
        for _ in range(STEPS):
            policy = pop.policy(pop.solve(policy, method, 0.01)[0])
        gap = performance(policy(ref["px"]), ref["px"])
        checks[f"paper_features_galerkin_l2_relative_difference_{method}"] = abs(
            galerkin / stored[method][0] - 1
        )
        if stored[method][1]:
            checks[f"paper_features_best_l2_relative_difference_{method}"] = abs(
                best / stored[method][1] - 1
            )
        checks[f"paper_features_final_gap_relative_difference_{method}"] = abs(
            gap / stored[method][2] - 1
        )
    # (c) composed derivatives and (d) the two factors of the BE matrix against direct quadrature
    feat = feature_set("mixed", 8, 45.0)
    pop = Population(feat, cfg)
    policy = pop.policy(pop.solve(Fixed("initial"), "PhiBE", 0.01)[0])
    x, h = np.array([-0.71, -0.13, 0.49, 1.17, 2.22]), 1e-3
    c0, d1, d2 = composed(feat, policy, x)
    near = [composed(feat, policy, x + j * h)[0] for j in (-2, -1, 1, 2)]
    checks["composed_first_derivative_max_error"] = float(
        np.max(abs(d1 - (near[0] - 8 * near[1] + 8 * near[2] - near[3]) / (12 * h)))
    )
    checks["composed_second_derivative_max_error"] = float(
        np.max(
            abs(d2 - (-near[0] + 16 * near[1] - 30 * c0 + 16 * near[2] - near[3]) / (12 * h * h))
        )
    )
    z = np.linspace(-9, 9, 6001)  # trapezoid rule for the Gaussian expectation
    w = np.exp(-0.5 * z * z)
    w = w / w.sum()
    rng = np.random.default_rng(0)
    xs, a1s = rng.uniform(-4, 4, 12), rng.uniform(-1, 1, 12)
    for dt in (0.2, 0.005):
        # (d1) E_Z Psi^pi(x + a1 dt + sqrt(dt) Z): Fourier formula against direct quadrature in Z
        comp = composed_values(feat, policy, pop.y)
        coeff = np.fft.fft(comp, axis=0)[pop.q % len(pop.y)] / len(pop.y)
        coeff = (coeff * np.where(pop.q % 2 == 0, 1.0, -1.0)[:, None]) @ pop.t
        fourier = (
            np.exp(1j * np.multiply.outer(xs + dt * a1s, pop.q)) * np.exp(-0.5 * dt * pop.q**2)
        ) @ coeff
        nxt = (xs[:, None] + dt * a1s[:, None] + math.sqrt(dt) * z[None, :]).ravel()
        direct = (
            (composed_values(feat, policy, nxt) @ pop.t).reshape(len(xs), len(z), -1)
            * w[None, :, None]
        ).sum(1)
        checks[f"BE_expectation_direct_quadrature_max_error_dt_{dt}"] = float(
            np.max(abs(fourier.real - direct))
        )
        # (d2) E_mu[Psi_r exp(i q (x + a1 dt))] against direct tensor quadrature
        psi = np.einsum("nrk,ak->nra", pop.pw, pop.mono)  # sqrt(w_x) Psi_r(x, a)
        worst = 0.0
        for q in (-40, -3, 0, 7, 100):
            phase = np.exp(1j * q * (pop.x[:, None] + dt * pop.a[None, :, 0])) * pop.wa[None, :]
            tensor = np.einsum("n,nra,na->r", pop.sw, psi, phase) * math.exp(-0.5 * dt * q * q)
            worst = max(worst, float(np.max(abs(tensor - pop.be_modes(dt)[:, q + cfg["qmax"]]))))
        checks[f"BE_modes_direct_tensor_max_error_dt_{dt}"] = worst
    return checks


class WithIntercept:
    """Append the constant function, with zero first and second derivatives."""

    def __init__(self, features):
        self.features = features
        self.size = features.size + 1

    def state(self, x):
        values = []
        for j, block in enumerate(self.features.state(x)):
            extra = np.zeros((len(x), 1, 3))
            if j == 0:
                extra[:, 0, 0] = 1.0
            values.append(np.concatenate([block, extra], axis=1))
        return tuple(values)


def small_steps():
    """Additional fixed-policy calculations discussed after the figure."""
    populations = {
        "state": Population(feature_set("state", 8), CFG),
        "mixed": Population(feature_set("mixed", 8, 45.0), CFG),
        "mixed+constant": Population(WithIntercept(feature_set("mixed", 8, 45.0)), CFG),
    }
    rows = []
    optimal = Fixed("optimal")
    for dt in (0.005, 0.001, 0.0001, 0.00001, 0.000001):
        for method in METHODS:
            native = Native(method, dt)
            coeff = native.evaluate(optimal(native.x))
            q = populations["state"].tensor(lambda x, a1, a2: native.q(coeff, x, a1, a2))
            for kind, pop in populations.items():
                scale = pop.parts(q)[1]
                best_error = pop.fitted(pop.project(q)) - q
                galerkin_error = pop.fitted(pop.solve(optimal, method, dt)[0]) - q
                rows.append(
                    dict(
                        kind=kind,
                        method=method,
                        dt=dt,
                        best=pop.parts(best_error)[1] / scale,
                        galerkin=pop.parts(galerkin_error)[1] / scale,
                    )
                )
    return rows


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    checks = validate(CFG)
    limits = {
        "gap_at_optimal": 1e-10,
        "paper_features": 2e-2,
        "first_derivative": 1e-7,
        "second_derivative": 1e-5,
        "BE_expectation": 1e-9,
        "BE_modes": 1e-12,
    }
    for key, value in checks.items():
        for name, limit in limits.items():
            if name in key:
                assert value < limit, (key, value)
    rows = []
    for kind, angle in [("action", None), ("state", None), ("mixed", 45.0)]:
        feat = feature_set(kind, 8, angle)
        rows.extend(experiment(feat, CFG, DTS, dict(kind=kind, coarse=8, angle=angle)))
        print(f"{kind} complete", flush=True)
    data = dict(quadrature=CFG, diagnostics=checks, rows=rows, small_steps=small_steps())
    (output / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
