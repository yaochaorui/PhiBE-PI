"""Shared CartPole physics and smooth reward for the rerun.

States use the physical order ``(x, x_dot, theta, theta_dot)``; theta is in
radians and is zero upright.  Forces are in newtons.  Control intervals and
integration steps are independent: every call ends exactly at its requested
control endpoint, and ``max_step`` is only the numerical integration cap.
The default cap is shared by data generation and every deployment setting.
"""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

INTEGRATION_DT = 0.001215
THETA_REWARD_SCALE = math.pi / 15.0  # 12 degrees, expressed in radians.
X_REWARD_SCALE = 2.4
ACTIONS = np.array([-50.0, 0.0, 50.0])


@dataclass(frozen=True)
class DynamicsParameters:
    mass_cart: float = 8.0
    mass_pole: float = 2.0
    half_length: float = 0.5
    gravity: float = 9.8


DEFAULT_PARAMETERS = DynamicsParameters()


def _states(states):
    states = np.asarray(states, dtype=np.float64)
    if states.ndim < 1 or states.shape[-1] != 4:
        raise ValueError("states must have shape (..., 4) in x,v,theta,omega order")
    return states


def reward(states):
    """Evaluate .01 + .99 exp[-3(theta/(12 deg))^2 - 3(x/2.4)^2]."""
    states = _states(states)
    exponent = -3.0 * (
        (states[..., 2] / THETA_REWARD_SCALE) ** 2 + (states[..., 0] / X_REWARD_SCALE) ** 2
    )
    return 0.01 + 0.99 * np.exp(exponent)


def dynamics(states, forces, parameters=DEFAULT_PARAMETERS):
    """Vectorized uniform-rod CartPole drift, with no added force noise.

    Cart position and pole angle evolve together under the held force.
    """
    states = _states(states)
    forces = np.broadcast_to(np.asarray(forces, dtype=np.float64), states.shape[:-1])
    theta = states[..., 2]
    omega = states[..., 3]
    cosine, sine = np.cos(theta), np.sin(theta)
    total_mass = parameters.mass_cart + parameters.mass_pole
    pole_mass_length = parameters.mass_pole * parameters.half_length
    temp = (forces + pole_mass_length * omega**2 * sine) / total_mass
    theta_acceleration = (parameters.gravity * sine - cosine * temp) / (
        parameters.half_length * (4.0 / 3.0 - parameters.mass_pole * cosine**2 / total_mass)
    )
    cart_acceleration = temp - pole_mass_length * theta_acceleration * cosine / total_mass
    return np.stack((states[..., 1], cart_acceleration, omega, theta_acceleration), axis=-1)


def failures(states, x_limit=X_REWARD_SCALE, theta_limit=THETA_REWARD_SCALE):
    """Test explicit episode boundaries; these are separate from reward scales.

    Either boundary may be ``np.inf``. Nonfinite states are always failures.
    Exactly reaching a finite boundary counts as failure.
    """
    states = _states(states)
    if x_limit <= 0.0 or theta_limit <= 0.0 or np.isnan(x_limit) or np.isnan(theta_limit):
        raise ValueError("failure limits must be positive (or infinity)")
    return (
        ~np.all(np.isfinite(states), axis=-1)
        | (np.abs(states[..., 0]) >= x_limit)
        | (np.abs(states[..., 2]) >= theta_limit)
    )


def _partition(duration, max_step):
    duration, max_step = float(duration), float(max_step)
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(max_step) or max_step <= 0.0:
        raise ValueError("max_step must be finite and positive")
    if duration == 0.0:
        return 0, 0.0
    ratio = duration / max_step
    # Avoid a spurious extra step for an integer ratio rounded upward by 1 ulp.
    count = max(1, int(np.ceil(ratio - 8.0 * np.finfo(float).eps * max(1.0, ratio))))
    return count, duration / count


def _rk4_step(states, forces, h, parameters, with_reward=False, beta=0.0, start_time=0.0):
    k1 = dynamics(states, forces, parameters)
    stage2 = states + (0.5 * h) * k1
    k2 = dynamics(stage2, forces, parameters)
    stage3 = states + (0.5 * h) * k2
    k3 = dynamics(stage3, forces, parameters)
    stage4 = states + h * k3
    k4 = dynamics(stage4, forces, parameters)
    result = states + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if with_reward:
        initial_discount = math.exp(-beta * start_time)
        half_discount = math.exp(-beta * (start_time + 0.5 * h))
        final_discount = math.exp(-beta * (start_time + h))
        reward_integral = (h / 6.0) * (
            initial_discount * reward(states)
            + 2.0 * half_discount * (reward(stage2) + reward(stage3))
            + final_discount * reward(stage4)
        )
        return result, reward_integral
    return result


def rk4_step(
    states, forces, h, parameters=DEFAULT_PARAMETERS, with_reward=False, beta=0.0, start_time=0.0
):
    """One RK4 step, optionally returning its discounted reward integral.

    When ``with_reward`` is true, return ``(next_states, reward_integral)``
    using the same RK4 stages to integrate exp(-beta*t) times reward. The
    stage clock starts at ``start_time``. This low-level helper does not
    impose the integration cap or perform failure checks.
    """
    if not np.isfinite(h) or h < 0:
        raise ValueError("h must be finite and nonnegative")
    if not np.isfinite(beta) or beta < 0 or not np.isfinite(start_time):
        raise ValueError("beta must be finite and nonnegative, and start_time finite")
    return _rk4_step(_states(states), forces, h, parameters, with_reward, beta, start_time)


def integrate_constant(
    states, forces, duration, max_step=INTEGRATION_DT, parameters=DEFAULT_PARAMETERS
):
    """Integrate a held force to its exact endpoint with RK4 steps <= max_step.

    No failure/reset logic is applied. This permits fixed-duration training
    transitions whose terminal flag is handled by their caller.
    """
    states = _states(states).copy()
    forces = np.broadcast_to(np.asarray(forces, dtype=np.float64), states.shape[:-1])
    count, h = _partition(duration, max_step)
    for _ in range(count):
        states = _rk4_step(states, forces, h, parameters)
    return states


@dataclass
class IntegrationResult:
    states: np.ndarray
    failed: np.ndarray
    elapsed: np.ndarray
    integrated_reward: np.ndarray


def integrate_with_failure(
    states,
    forces,
    duration,
    max_step=INTEGRATION_DT,
    x_limit=X_REWARD_SCALE,
    theta_limit=THETA_REWARD_SCALE,
    parameters=DEFAULT_PARAMETERS,
    beta=0.0,
    start_time=0.0,
):
    """Integrate held forces, stopping each trajectory at its first failed step.

    Failure detection is at RK4 substep endpoints, not only at action updates.
    ``elapsed`` therefore locates a crossing to within one integration step;
    it is not a continuous event-root estimate. Initially failed trajectories
    have zero elapsed time and zero reward. The reward integral follows the
    same RK4 stages and includes time up to the detected terminal endpoint.
    Set ``beta`` to integrate exp(-beta*t)*reward, using a clock starting at
    ``start_time``; the default beta=0 yields the undiscounted integral.
    """
    initial = _states(states)
    shape = initial.shape[:-1]
    state = initial.reshape(-1, 4).copy()
    force = np.broadcast_to(np.asarray(forces, dtype=np.float64), shape).reshape(-1)
    failed = failures(state, x_limit, theta_limit)
    elapsed = np.zeros(len(state), dtype=float)
    integrated_reward = np.zeros(len(state), dtype=float)
    count, h = _partition(duration, max_step)
    if not np.isfinite(beta) or beta < 0 or not np.isfinite(start_time):
        raise ValueError("beta must be finite and nonnegative, and start_time finite")
    for step in range(count):
        active = ~failed
        if not np.any(active):
            break
        state[active], increment = _rk4_step(
            state[active], force[active], h, parameters, True, beta, start_time + step * h
        )
        integrated_reward[active] += increment
        # Multiplication avoids time drift from repeated accumulation.
        elapsed[active] = float(duration) if step + 1 == count else (step + 1) * h
        failed[active] = failures(state[active], x_limit, theta_limit)
    return IntegrationResult(
        states=state.reshape(initial.shape),
        failed=failed.reshape(shape),
        elapsed=elapsed.reshape(shape),
        integrated_reward=integrated_reward.reshape(shape),
    )


class StateRBFBasis:
    """Gaussian state RBFs plus an intercept, with analytic state derivatives.

    ``centers`` are physical state coordinates. By default their scaled
    coordinates form the 3^4 tensor grid {-1, 0, 1}^4. ``width`` is the
    Gaussian standard deviation in scaled coordinates. Feature zero is the
    constant intercept. ``gradient`` has shape (..., n_features, 4).
    """

    def __init__(self, scales=None, centers=None, width=1.0):
        if scales is None:
            scales = [X_REWARD_SCALE, 2.0, THETA_REWARD_SCALE, 2.0]
        self.scales = np.asarray(scales, dtype=np.float64)
        if (
            self.scales.shape != (4,)
            or not np.all(np.isfinite(self.scales))
            or np.any(self.scales <= 0.0)
        ):
            raise ValueError("scales must contain four finite positive values")
        self.width = float(width)
        if not np.isfinite(self.width) or self.width <= 0.0:
            raise ValueError("width must be finite and positive")
        if centers is None:
            centers = np.array(list(product([-1.0, 0.0, 1.0], repeat=4))) * self.scales
        self.centers = np.asarray(centers, dtype=np.float64)
        if (
            self.centers.ndim != 2
            or self.centers.shape[1] != 4
            or not np.all(np.isfinite(self.centers))
        ):
            raise ValueError("centers must have shape (n_centers,4) and be finite")
        self.n_features = len(self.centers) + 1

    def transform(self, states):
        states = _states(states)
        offset = (states[..., None, :] - self.centers) / (self.scales * self.width)
        value = np.exp(-0.5 * np.sum(offset**2, axis=-1))
        return np.concatenate((np.ones((*states.shape[:-1], 1)), value), axis=-1)

    __call__ = transform

    def gradient(self, states):
        states = _states(states)
        feature = self.transform(states)[..., 1:]
        offset = (states[..., None, :] - self.centers) / (self.scales * self.width) ** 2
        derivative = -feature[..., :, None] * offset
        return np.concatenate((np.zeros((*states.shape[:-1], 1, 4)), derivative), axis=-2)

    grad = gradient
