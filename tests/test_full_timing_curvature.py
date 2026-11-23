"""Regression tests for full within-block timing DA curvature."""
import unittest
import numpy as np

from ptablox.likelihood.frozen_timing import FrozenBlockQuadraticLogLike


class FullCurvatureRegression(unittest.TestCase):
    def test_auto_retains_correlations_for_large_blocks_and_permuted_order(self):
        rng = np.random.default_rng(42)
        for dimension in (1, 4, 8, 16):
            q, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
            precision = (q * np.geomspace(.1, 100, dimension)) @ q.T
            mean = rng.normal(size=dimension)

            def exact(x):
                delta = x - mean
                return -.5 * delta @ precision @ delta

            order = rng.permutation(dimension)
            screen = FrozenBlockQuadraticLogLike.from_exact(
                exact, np.zeros(dimension), order, [f'p{i}' for i in order],
                {'joint': order}, hessian='auto', max_full_block_size=3, step=.1)
            self.assertEqual(screen.block_hessian_modes['joint'], 'full')
            for x in rng.normal(size=(5, dimension)):
                self.assertAlmostEqual(screen(x), exact(x), places=7)

    def test_correlated_return_move_is_not_screened_out(self):
        precision = np.array([[100., -99., 0., 0.], [-99., 100., 0., 0.],
                              [0., 0., 2., .5], [0., 0., .5, 2.]])
        exact = lambda x: -.5 * x @ precision @ x

        def make(mode):
            return FrozenBlockQuadraticLogLike.from_exact(
                exact, np.zeros(4), range(4), list('abcd'), {'joint': range(4)},
                hessian=mode, max_full_block_size=3, step=.1)

        x, y = np.array([10., 10., 0., 0.]), np.array([9.9, 9.9, 0., 0.])
        delta_exact = exact(y) - exact(x)

        def da_probability(screen):
            delta_screen = screen(y) - screen(x)
            return np.exp(min(0., delta_screen) + min(0., delta_exact-delta_screen))

        self.assertGreater(delta_exact, 0)
        self.assertLess(da_probability(make('diagonal')), 1.e-80)
        self.assertAlmostEqual(da_probability(make('auto')), 1., places=9)

    def test_explicit_hessian_modes_remain_available(self):
        for mode in ('full', 'diagonal', 'none'):
            screen = FrozenBlockQuadraticLogLike.from_exact(
                lambda x: -.5*np.sum(x)**2, np.zeros(4), range(4), list('abcd'),
                {'joint': range(4)}, hessian=mode)
            self.assertEqual(screen.block_hessian_modes['joint'], mode)


if __name__ == '__main__':
    unittest.main()
