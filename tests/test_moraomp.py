import unittest
from fractions import Fraction as F

from moraomp.core import (
    allocate_attempts, census_wins, clone_examples, combined_eta,
    demo_examples, denoising_tradeoff, embodiment_examples, eta_crossing,
    evaluate, expected_resets, horizon_success, many_scaling, omp_examples,
    optimal_refresh, oracle_examples, planner_correctness, policy_success,
    render_flip, replan_examples, revisit_eta, strategy_table,
    verified_but_fails_real, verify_stats,
)


class TestMoraOmp(unittest.TestCase):
    def setUp(self):
        self.rows = strategy_table()

    def test_clone_loses_mean_wins_worst(self):
        self.assertLess(self.rows["clone"]["mean"], self.rows["demo"]["mean"])
        self.assertGreater(self.rows["clone"]["worst"],
                           self.rows["demo"]["worst"])

    def test_omp_and_replan_beat_demo_and_clone(self):
        for name in ("omp", "omp_replan3"):
            self.assertGreater(self.rows[name]["mean"],
                               self.rows["demo"]["mean"])
            self.assertGreater(self.rows[name]["mean"],
                               self.rows["clone"]["mean"])
        self.assertGreater(self.rows["omp_replan3"]["mean"],
                           self.rows["omp"]["mean"])
        self.assertLess(self.rows["omp_replan3"]["mean"],
                        self.rows["oracle"]["mean"])

    def test_render_flip_half_is_half(self):
        for corr in (F(0), F(1, 4), F(3, 4), F(1)):
            self.assertEqual(render_flip(corr, F(1, 2)), F(1, 2))

    def test_perfect_verifier_keeps_only_correct(self):
        keep, corr, false_share = verify_stats(F(1, 3), detect=F(1),
                                               false_reject=F(0))
        self.assertEqual(keep, F(1, 3))
        self.assertEqual(corr, F(1))
        self.assertEqual(false_share, F(0))

    def test_useless_verifier_is_clone_with_render_noise(self):
        # detect=0, false_reject=0 keeps everything; only eta differs.
        ex = omp_examples(detect=F(0), false_reject=F(0), eta=F(0))
        self.assertEqual(evaluate(ex)[1], evaluate(clone_examples())[1])

    def test_eta_crossings_bracket(self):
        cross_demo = eta_crossing(self.rows["demo"]["mean"])
        cross_clone = eta_crossing(self.rows["clone"]["mean"])
        self.assertTrue(F(1, 4) < cross_demo < F(1, 3))
        self.assertTrue(cross_demo < cross_clone < F(1, 2))
        at = evaluate(omp_examples(eta=cross_demo))[1]
        self.assertEqual(at, self.rows["demo"]["mean"])

    def test_selection_bias_keep_decreases_with_shift(self):
        keeps = [verify_stats(planner_correctness(s))[0] for s in range(5)]
        self.assertEqual(keeps, sorted(keeps, reverse=True))
        shares = [verify_stats(planner_correctness(s))[2] for s in range(5)]
        self.assertEqual(shares, sorted(shares))

    def test_replan_one_attempt_equals_omp(self):
        ex, attempts = replan_examples(attempts=1)
        self.assertEqual(evaluate(ex)[1], evaluate(omp_examples())[1])
        self.assertEqual(attempts, F(5))

    def test_replan_attempts_between_layouts_and_cap(self):
        _, attempts = replan_examples(attempts=3)
        self.assertTrue(F(5) < attempts < F(15))

    def test_blind_spot_kills_replan(self):
        ex, _ = replan_examples(blind=F(1))
        self.assertLess(evaluate(ex)[1], self.rows["clone"]["mean"])
        ex_half, _ = replan_examples(blind=F(1, 2))
        self.assertLess(evaluate(ex_half)[1], self.rows["omp"]["mean"])

    def test_many_clone_peaks_early_then_declines(self):
        rows = many_scaling()
        clone_means = [r["clone"][0] for r in rows]
        self.assertEqual(max(range(len(rows)), key=lambda i: clone_means[i]), 1)
        omp_means = [r["omp"][0] for r in rows]
        self.assertEqual(max(range(len(rows)), key=lambda i: omp_means[i]), 4)

    def test_allocation_optimal_beats_uniform_and_skips_hardest(self):
        alloc, best, uniform = allocate_attempts(8)
        self.assertGreater(best, uniform)
        self.assertEqual(alloc[4], 0)
        alloc15, best15, uniform15 = allocate_attempts(15)
        self.assertEqual(alloc15, (3, 3, 3, 3, 3))
        self.assertEqual(best15, uniform15)

    def test_census_counts(self):
        counts = census_wins()
        self.assertEqual(counts["cells"], 81)
        self.assertEqual(counts["replan_beats_omp"], 81)
        self.assertLess(counts["omp_beats_demo"], counts["omp_beats_clone"])

    def test_combined_and_revisit_eta(self):
        self.assertEqual(combined_eta(F(0), F(0)), F(0))
        self.assertGreater(combined_eta(F(1, 8), F(1, 4)), F(1, 4))
        self.assertLess(revisit_eta(F(1, 16), F(1, 8), 5, memory=F(4)),
                        revisit_eta(F(1, 16), F(1, 8), 5, memory=F(1)))
        self.assertEqual(revisit_eta(F(1, 16), F(1, 8), 0), F(1, 16))

    def test_embodiment_prior_saturates_and_decays(self):
        self.assertEqual(embodiment_examples(0, 0), F(1, 4))
        self.assertGreater(embodiment_examples(0, 5000),
                           embodiment_examples(0, 1000))
        self.assertGreater(embodiment_examples(0, 5000),
                           embodiment_examples(3, 5000))
        self.assertLess(embodiment_examples(0, 10 ** 9), F(3, 4))

    def test_verified_but_fails_increases_with_shift(self):
        vals = [verified_but_fails_real(s) for s in range(5)]
        self.assertEqual(vals, sorted(vals))
        self.assertGreater(vals[-1], F(2, 5))

    def test_horizon_refresh_helps(self):
        self.assertLess(horizon_success(12), horizon_success(12, refresh_every=3))
        self.assertLess(horizon_success(12, refresh_every=3),
                        horizon_success(12, refresh_every=2))
        self.assertEqual(horizon_success(12, refresh_every=1), F(1))

    def test_optimal_refresh_spacing_grows_with_cost(self):
        _, cheap = optimal_refresh(12, refresh_cost=F(1, 20))
        _, dear = optimal_refresh(12, refresh_cost=F(1, 5))
        self.assertGreater(len(cheap), len(dear))
        self.assertEqual(dear, (4, 8))

    def test_denoising_optimum_at_four_steps(self):
        effs = [denoising_tradeoff(k)[2] for k in range(1, 9)]
        self.assertEqual(max(range(8), key=lambda i: effs[i]), 3)
        self.assertEqual(denoising_tradeoff(4)[1], F(24))

    def test_policy_success_prior_only(self):
        self.assertEqual(policy_success([], 0), F(1, 4))
        self.assertGreater(policy_success(demo_examples(), 0),
                           policy_success(demo_examples(), 4))

    def test_oracle_symmetric(self):
        per, _, _ = evaluate(oracle_examples())
        self.assertEqual(per[0], per[4])
        self.assertEqual(per[1], per[3])

    def test_expected_resets(self):
        self.assertEqual(expected_resets(F(1, 2), 20), F(40))
        self.assertGreater(expected_resets(F(18, 100), 20),
                           expected_resets(F(66, 100), 20))


if __name__ == "__main__":
    unittest.main()
