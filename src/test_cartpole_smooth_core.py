"""Numerical checks for CartPole's reward, physics and common integrator."""

import math
import unittest

import numpy as np

import cartpole_smooth_core as cp


class CartPoleCoreChecks(unittest.TestCase):
    def test_reward_exact_reference_values_and_symmetry(self):
        states = np.zeros((5, 4))
        states[1, 2] = math.pi / 15.0
        states[2, 0] = 2.4
        states[3, [0, 2]] = [2.4, math.pi / 15.0]
        states[4] = [0.4, 7.0, -0.13, -9.0]
        expected = [
            0.9999999999999999,
            0.01 + 0.99 * math.exp(-3),
            0.01 + 0.99 * math.exp(-3),
            0.01 + 0.99 * math.exp(-6),
        ]
        np.testing.assert_allclose(cp.reward(states)[:4], expected, rtol=1e-15, atol=1e-15)
        np.testing.assert_array_equal(cp.reward(states), cp.reward(-states))
        self.assertEqual(cp.reward(np.zeros(4)), 1.0)
        self.assertEqual(cp.reward(np.array([1e4, 0, 1e4, 0])), 0.01)
        np.testing.assert_array_equal(cp.reward(states), cp.reward(states * [1, 0, 1, 0]))

    def test_angular_dynamics_match_original_and_cart_balance(self):
        rng = np.random.default_rng(891)
        state = rng.uniform(-1.5, 1.5, (100, 4))
        force = rng.choice(cp.ACTIONS, len(state))
        angle, omega = state[:, 2], state[:, 3]
        alpha, mass, length = 1.0 / 10.0, 2.0, 0.5
        expected = (
            9.8 * np.sin(angle)
            - alpha * mass * length * omega**2 * np.sin(2 * angle) / 2
            - alpha * np.cos(angle) * force
        ) / ((4.0 / 3.0) * length - alpha * mass * length * np.cos(angle) ** 2)
        actual = cp.dynamics(state, force)
        np.testing.assert_allclose(actual[:, 3], expected, rtol=2e-14, atol=2e-14)
        # Horizontal total momentum balance of cart and uniform pole.
        recovered_force = 10.0 * actual[:, 1] + mass * length * (
            actual[:, 3] * np.cos(angle) - omega**2 * np.sin(angle)
        )
        np.testing.assert_allclose(recovered_force, force, atol=2e-14, rtol=2e-14)
        np.testing.assert_array_equal(actual[:, [0, 2]], state[:, [1, 3]])
        np.testing.assert_allclose(cp.dynamics(-state, -force), -actual, atol=0, rtol=0)

    def test_rk4_fourth_order_convergence(self):
        initial = np.array([[0.2, 0.4, 0.3, 0.8], [-0.1, -0.6, -0.4, -0.5]])
        force = np.array([50.0, -50.0])
        reference = cp.integrate_constant(initial, force, 0.1215, 0.0001)
        coarse = cp.integrate_constant(initial, force, 0.1215, 0.01215)
        fine = cp.integrate_constant(initial, force, 0.1215, 0.006075)
        errors = [np.max(np.abs(coarse - reference)), np.max(np.abs(fine - reference))]
        self.assertLess(errors[1], errors[0] / 12.0)
        self.assertGreater(errors[1], errors[0] / 20.0)
        production = cp.integrate_constant(initial, force, 0.1215)
        np.testing.assert_allclose(production, reference, rtol=0, atol=1e-10)

    def test_independent_high_accuracy_solver_when_available(self):
        try:
            from scipy.integrate import solve_ivp
        except ImportError:
            self.skipTest("SciPy is optional; RK4 convergence is checked independently of it")
        initial = np.array([0.3, -0.4, 0.2, 0.6])

        # Independently spell out both acceleration equations in the reference RHS.
        def rhs(_, state):
            _, velocity, angle, omega = state
            sine, cosine = np.sin(angle), np.cos(angle)
            angle_acc = (9.8 * sine - 0.1 * omega**2 * sine * cosine - 5 * cosine) / (
                2 / 3 - 0.1 * cosine**2
            )
            return [
                velocity,
                5 + 0.1 * omega**2 * sine - 0.1 * angle_acc * cosine,
                omega,
                angle_acc,
            ]

        reference = solve_ivp(rhs, (0, 0.1215), initial, method="DOP853", rtol=1e-13, atol=1e-14)
        self.assertTrue(reference.success)
        np.testing.assert_allclose(
            cp.integrate_constant(initial, 50.0, 0.1215), reference.y[:, -1], rtol=0, atol=1e-10
        )

    def test_control_endpoint_and_split_interval(self):
        initial = np.array([[0.0, 0.2, 0.08, -0.1], [0.1, -0.3, -0.1, 0.4]])
        force = [-50.0, 50.0]
        direct = cp.integrate_constant(initial, force, 0.1215)
        split = initial.copy()
        for _ in range(100):
            split = cp.integrate_constant(split, force, 0.001215)
        np.testing.assert_allclose(direct, split, rtol=0, atol=3e-15)
        # A control interval shorter than the cap must still be advanced exactly.
        short = cp.integrate_constant(initial, force, 0.0001)
        fine = cp.integrate_constant(initial, force, 0.0001, 0.00001)
        np.testing.assert_allclose(short, fine, rtol=0, atol=2e-15)
        np.testing.assert_array_equal(cp.integrate_constant(initial, force, 0), initial)
        for duration, cap in [(-1, 0.01), (0.1, 0), (np.inf, 0.01), (0.1, np.nan)]:
            with self.assertRaises(ValueError):
                cp.integrate_constant(initial, force, duration, cap)

    def test_failure_detection_inside_control_interval_and_reward_integral(self):
        # theta=omega=force=0 is an exact solution, with constant cart velocity.
        initial = np.array([[2.399, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [2.4, 0.0, 0.0, 0.0]])
        result = cp.integrate_with_failure(initial, 0.0, 0.1215)
        np.testing.assert_array_equal(result.failed, [True, False, True])
        np.testing.assert_allclose(result.elapsed, [0.001215, 0.1215, 0], rtol=0, atol=0)
        np.testing.assert_allclose(result.states[0], [2.400215, 1.0, 0.0, 0.0], rtol=0, atol=1e-15)
        self.assertAlmostEqual(result.integrated_reward[1], 0.1215, places=14)
        self.assertEqual(result.integrated_reward[2], 0.0)
        self.assertLess(result.integrated_reward[0], result.elapsed[0])
        scalar = cp.integrate_with_failure(np.zeros(4), 0, 0.001215)
        self.assertEqual(scalar.states.shape, (4,))
        self.assertFalse(scalar.failed)
        self.assertAlmostEqual(float(scalar.integrated_reward), 0.001215)

    def test_basis_analytic_gradient_and_dimensions(self):
        basis = cp.StateRBFBasis()
        states = np.random.default_rng(340).uniform(-0.3, 0.3, (5, 4))
        values = basis(states)
        gradient = basis.gradient(states)
        self.assertEqual(values.shape, (5, 82))
        self.assertEqual(gradient.shape, (5, 82, 4))
        np.testing.assert_array_equal(values[:, 0], 1.0)
        np.testing.assert_array_equal(gradient[:, 0], 0.0)
        for axis in range(4):
            offset = np.eye(4)[axis] * 1e-6
            numerical = (basis(states + offset) - basis(states - offset)) / 2e-6
            np.testing.assert_allclose(gradient[:, :, axis], numerical, atol=2e-10, rtol=3e-7)
        self.assertEqual(basis(states[0]).shape, (82,))
        self.assertEqual(basis.gradient(states[0]).shape, (82, 4))

    def test_discounted_reward_quadrature_matches_exact_constant_solution(self):
        beta, start, duration = 0.7, 3.2, 0.1215
        result = cp.integrate_with_failure(np.zeros(4), 0.0, duration, beta=beta, start_time=start)
        exact = math.exp(-beta * start) * (-math.expm1(-beta * duration)) / beta
        self.assertAlmostEqual(float(result.integrated_reward), exact, places=14)
        following = cp.integrate_with_failure(
            np.zeros(4), 0.0, duration, beta=beta, start_time=start + duration
        )
        total = cp.integrate_with_failure(
            np.zeros(4), 0.0, 2 * duration, beta=beta, start_time=start
        )
        self.assertAlmostEqual(
            float(result.integrated_reward + following.integrated_reward),
            float(total.integrated_reward),
            places=15,
        )
        one_state, one_integral = cp.rk4_step(
            np.zeros(4), 0.0, cp.INTEGRATION_DT, with_reward=True, beta=beta, start_time=start
        )
        np.testing.assert_array_equal(one_state, np.zeros(4))
        self.assertAlmostEqual(
            float(one_integral),
            math.exp(-beta * start) * (-math.expm1(-beta * cp.INTEGRATION_DT)) / beta,
            places=15,
        )

    def test_nonfinite_states_are_terminal_even_without_geometric_limits(self):
        states = np.array([[0.0, np.nan, 0.0, 0.0], [0.0, 0.0, 0.0, np.inf], [0.0, 0.0, 0.0, 0.0]])
        result = cp.integrate_with_failure(states, 0.0, 0.01, x_limit=np.inf, theta_limit=np.inf)
        np.testing.assert_array_equal(result.failed, [True, True, False])
        np.testing.assert_array_equal(result.elapsed, [0.0, 0.0, 0.01])
        np.testing.assert_allclose(result.integrated_reward, [0.0, 0.0, 0.01], atol=1e-16)


if __name__ == "__main__":
    unittest.main()
