"""Independent NumPy-reference checks for the accelerated CartPole backend."""

import ctypes
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cartpole_smooth_core as cp


class CartPoleBackendChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="cartpole-backend-test-")
        library = Path(cls.temporary.name) / "cartpole.so"
        source = Path(__file__).with_name("_cartpole_smooth.cpp")
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", str(source), "-o", str(library)],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.lib = ctypes.CDLL(str(library))
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        integer, scalar = ctypes.c_int, ctypes.c_double
        cls.lib.cp_generate.argtypes = [
            doubles,
            ints,
            integer,
            scalar,
            scalar,
            scalar,
            doubles,
            doubles,
            doubles,
            doubles,
            doubles,
            doubles,
            ints,
        ]
        cls.lib.cp_generate.restype = None
        cls.lib.cp_evaluate.argtypes = [
            doubles,
            integer,
            doubles,
            doubles,
            doubles,
            integer,
            scalar,
            scalar,
            scalar,
            integer,
            ints,
            integer,
            scalar,
            integer,
            integer,
            doubles,
            doubles,
            doubles,
        ]
        cls.lib.cp_evaluate.restype = None

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def generate(self, resets, actions, dt=0.1215, h=cp.INTEGRATION_DT, beta=0.5):
        resets, actions = (
            np.ascontiguousarray(resets),
            np.ascontiguousarray(actions, dtype=np.int32),
        )
        n = len(actions)
        state, following = np.zeros((n, 4)), np.zeros((n, 4))
        elapsed, reward, integral, discounted = [np.zeros(n) for _ in range(4)]
        done = np.zeros(n, dtype=np.int32)
        self.lib.cp_generate(
            resets,
            actions,
            n,
            dt,
            h,
            beta,
            state,
            following,
            elapsed,
            reward,
            integral,
            discounted,
            done,
        )
        return state, following, elapsed, reward, integral, discounted, done

    def test_generated_trajectory_matches_numpy_including_resets(self):
        rng = np.random.default_rng(87)
        resets = rng.uniform(-0.2, 0.2, (18, 4))
        actions = rng.integers(0, 3, 18)
        state, following, elapsed, reward, integral, discounted, done = self.generate(
            resets, actions
        )
        current = resets[0].copy()
        for i, action in enumerate(actions):
            np.testing.assert_allclose(state[i], current, rtol=0, atol=8e-15)
            self.assertAlmostEqual(reward[i], float(cp.reward(current)), places=13)
            regular = cp.integrate_with_failure(current, cp.ACTIONS[action], 0.1215)
            discount = cp.integrate_with_failure(current, cp.ACTIONS[action], 0.1215, beta=0.5)
            np.testing.assert_allclose(following[i], regular.states, rtol=0, atol=8e-14)
            self.assertAlmostEqual(elapsed[i], float(regular.elapsed), places=14)
            self.assertEqual(bool(done[i]), bool(regular.failed))
            self.assertAlmostEqual(integral[i], float(regular.integrated_reward), places=13)
            self.assertAlmostEqual(discounted[i], float(discount.integrated_reward), places=13)
            current = resets[i + 1] if done[i] and i + 1 < len(actions) else regular.states
        self.assertGreater(np.count_nonzero(done), 0)

    def test_early_terminal_time_is_independent_of_action_interval(self):
        resets = np.array([[2.399, 1.0, 0.0, 0.0]])
        actions = np.array([1])
        full = self.generate(resets, actions)
        short = self.generate(resets, actions, dt=0.001215)
        for index in range(1, 7):
            np.testing.assert_allclose(full[index], short[index], rtol=0, atol=2e-15)
        self.assertEqual(full[-1][0], 1)
        self.assertEqual(full[2][0], cp.INTEGRATION_DT)

    def test_evaluation_matches_numpy_and_logs_share_physical_trajectory(self):
        rng = np.random.default_rng(750)
        basis = cp.StateRBFBasis(width=0.8)
        weights = rng.normal(0, 0.3, (3, basis.n_features))
        initial = rng.uniform(-0.05, 0.05, (3, 4))
        normalized_centers = np.ascontiguousarray(basis.centers / basis.scales)
        h, steps, stride, beta = cp.INTEGRATION_DT, 80, 10, 0.5
        horizon = steps * h
        log_strides = np.array([1, 10, 100], dtype=np.int32)
        output = np.zeros((len(initial), len(log_strides), 7))
        angle_hist, position_hist = np.zeros(12), np.zeros(12)
        self.lib.cp_evaluate(
            initial,
            len(initial),
            weights,
            normalized_centers,
            basis.scales,
            basis.n_features,
            basis.width,
            horizon,
            h,
            stride,
            log_strides,
            len(log_strides),
            beta,
            12,
            len(initial),
            output,
            angle_hist,
            position_hist,
        )
        expected_angle_hist, expected_position_hist = np.zeros(12), np.zeros(12)
        for e, start in enumerate(initial):
            state = start.copy()
            sums = np.zeros((len(log_strides), 3))
            counts = np.zeros(len(log_strides))
            integral, discounted, elapsed = 0.0, 0.0, 0.0
            failed = bool(cp.failures(state))
            for k in range(steps):
                if failed:
                    break
                for z, log_stride in enumerate(log_strides):
                    if k % log_stride == 0:
                        sums[z] += [cp.reward(state), abs(state[2]), abs(state[0])]
                        counts[z] += 1
                if k % stride == 0:
                    action = int(np.argmax(weights @ basis(state)))
                expected_angle_hist[min(11, int(abs(state[2]) / cp.THETA_REWARD_SCALE * 12))] += h
                expected_position_hist[min(11, int(abs(state[0]) / 2.4 * 12))] += h
                _, undisc = cp.rk4_step(state, cp.ACTIONS[action], h, with_reward=True)
                state, disc = cp.rk4_step(
                    state, cp.ACTIONS[action], h, with_reward=True, beta=beta, start_time=k * h
                )
                integral += undisc
                discounted += disc
                elapsed = (k + 1) * h
                failed = bool(cp.failures(state))
            for z in range(len(log_strides)):
                expected = [
                    *(sums[z] / max(1, counts[z])),
                    elapsed,
                    float(failed),
                    integral / horizon,
                    discounted,
                ]
                np.testing.assert_allclose(output[e, z], expected, rtol=0, atol=2e-14)
            np.testing.assert_array_equal(
                output[e, :, 3:], np.broadcast_to(output[e, 0, 3:], (3, 4))
            )
        np.testing.assert_allclose(angle_hist, expected_angle_hist, rtol=0, atol=1e-15)
        np.testing.assert_allclose(position_hist, expected_position_hist, rtol=0, atol=1e-15)
        self.assertGreater(np.max(np.abs(output[:, 0, :3] - output[:, 2, :3])), 1e-6)


class CartPoleLearnerChecks(unittest.TestCase):
    def test_weighted_phibe_system_matches_finite_difference_policy_gradient(self):
        import cartpole_smooth as runner

        cfg = runner.Config(max_iterations=2, temperature=0.7)
        basis = cp.StateRBFBasis(
            centers=np.array(
                [[0.0, 0.0, 0.0, 0.0], [1.2, 1.0, 0.1, 0.3], [-1.0, -0.8, -0.15, -0.4]]
            ),
            width=0.8,
        )
        states = np.array(
            [
                [0.1, 0.2, 0.02, 0.3],
                [-0.1, 0.5, -0.06, -0.1],
                [0.2, -0.3, 0.08, 0.2],
                [0.0, 0.0, 0.208, 0.5],
                [2.399, 1.0, 0.0, 0.0],
                [-0.2, 0.1, -0.02, 0.4],
            ]
        )
        actions = np.array([0, 1, 2, 0, 1, 2])
        integrated = cp.integrate_with_failure(states, cp.ACTIONS[actions], cfg.train_dt)
        data = dict(
            states=states,
            actions=actions,
            next_states=integrated.states,
            elapsed=integrated.elapsed,
            rewards=cp.reward(states),
            dones=integrated.failed,
        )
        self.assertGreater(np.count_nonzero(integrated.failed), 0)
        self.assertGreater(np.count_nonzero(~integrated.failed), 0)
        n, m = len(states), basis.n_features
        fixed_weights = np.random.default_rng(447).normal(0, 4.0, (3, m))
        captured = []

        def capture_solve(system, rhs, **_):
            captured.append((system.copy(), rhs.copy()))
            return fixed_weights.ravel().copy()

        with mock.patch.object(runner.scipy.linalg, "solve", side_effect=capture_solve):
            runner.fit_policy(data, "PhiBE", cfg, basis)
        self.assertEqual(len(captured), 2)

        def policy_features(state):
            feature = basis(state)
            logit = cfg.beta * (fixed_weights @ feature) / cfg.temperature
            probability = np.exp(logit - logit.max())
            probability /= probability.sum()
            return (probability[:, None] * feature[None, :]).ravel()

        expected_system = np.eye(3 * m) * cfg.ridge / n
        expected_rhs = np.zeros(3 * m)
        for i, state in enumerate(states):
            feature = np.zeros((3, m))
            feature[actions[i]] = basis(state)
            feature = feature.ravel()
            tau = integrated.elapsed[i]
            weight = tau / cfg.train_dt
            if integrated.failed[i]:
                residual = cfg.beta * feature + policy_features(state) / tau
            else:
                drift = (integrated.states[i] - state) / tau
                epsilon = 1e-7
                derivative = (
                    policy_features(state + epsilon * drift)
                    - policy_features(state - epsilon * drift)
                ) / (2 * epsilon)
                residual = cfg.beta * feature - derivative
            expected_system += weight * np.outer(feature, residual) / n
            expected_rhs += weight * feature * cp.reward(state) / n
        np.testing.assert_allclose(captured[1][0], expected_system, rtol=1e-7, atol=2e-9)
        np.testing.assert_allclose(captured[1][1], expected_rhs, rtol=1e-14, atol=1e-14)

    def test_weighted_be_system_has_absorbing_bootstrap_and_frozen_reward(self):
        import cartpole_smooth as runner

        cfg = runner.Config(max_iterations=1)
        basis = cp.StateRBFBasis(centers=np.zeros((1, 4)))
        states = np.array([[0.0, 0.3, 0.05, -0.2], [2.399, 1.0, 0.0, 0.0]])
        actions = np.array([0, 1])
        integrated = cp.integrate_with_failure(states, cp.ACTIONS[actions], cfg.train_dt)
        data = dict(
            states=states,
            actions=actions,
            next_states=integrated.states,
            elapsed=integrated.elapsed,
            rewards=cp.reward(states),
            dones=integrated.failed,
        )
        captured = []

        def capture_solve(system, rhs, **_):
            captured.append((system.copy(), rhs.copy()))
            return np.ones(3 * basis.n_features)

        with mock.patch.object(runner.scipy.linalg, "solve", side_effect=capture_solve):
            runner.fit_policy(data, "BE", cfg, basis)
        n, m = len(states), basis.n_features
        expected_system = np.eye(3 * m) * cfg.ridge / n
        expected_rhs = np.zeros(3 * m)
        for i, state in enumerate(states):
            feature = np.zeros((3, m))
            feature[actions[i]] = basis(state)
            feature = feature.ravel()
            continuation = np.tile(basis(integrated.states[i]) / 3, 3)
            tau, terminal = integrated.elapsed[i], integrated.failed[i]
            weight = tau / cfg.train_dt
            residual = feature - np.exp(-cfg.beta * tau) * (1 - terminal) * continuation
            target = cp.reward(state) * (-np.expm1(-cfg.beta * tau)) / (1 - cfg.gamma)
            expected_system += weight * np.outer(feature, residual) / n
            expected_rhs += weight * feature * target / n
        np.testing.assert_allclose(captured[0][0], expected_system, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(captured[0][1], expected_rhs, rtol=1e-14, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
