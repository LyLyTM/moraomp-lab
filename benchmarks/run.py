"""Print the 10 exact benchmark tables for moraomp-lab."""

from fractions import Fraction as F

from moraomp.core import (
    allocate_attempts, census_wins, combined_eta, denoising_tradeoff,
    embodiment_examples, eta_crossing, evaluate, horizon_success,
    many_scaling, omp_examples, optimal_refresh, planner_correctness,
    replan_examples, revisit_eta, strategy_table, verified_but_fails_real,
    verify_stats,
)


def fmt(x):
    return f"{float(x):.4f}"


def main():
    rows = strategy_table()

    print("== 1. Strategies at defaults (mean / worst over layouts 0..4) ==")
    for name in ("demo", "clone", "omp", "omp_replan3", "oracle"):
        r = rows[name]
        print(f"{name:12s} mean={fmt(r['mean'])} worst={fmt(r['worst'])} "
              f"per={[fmt(x) for x in r['per']]}")
    print(f"replan expected attempts = "
          f"{fmt(rows['omp_replan3']['expected_attempts'])}")

    print("\n== 2. Render noise eta sweep (OMP mean) and exact crossings ==")
    for eta in (F(0), F(1, 16), F(1, 8), F(1, 4), F(3, 8), F(1, 2)):
        print(f"eta={fmt(eta)} omp_mean={fmt(evaluate(omp_examples(eta=eta))[1])}")
    print(f"eta crossing vs demo  = {fmt(eta_crossing(rows['demo']['mean']))}")
    print(f"eta crossing vs clone = {fmt(eta_crossing(rows['clone']['mean']))}")
    print(f"combined head=1/8 wrist=1/4 eta = {fmt(combined_eta(F(1, 8), F(1, 4)))}")

    print("\n== 3. Verification filter per layout (selection bias) ==")
    for s in range(5):
        keep, corr, false_share = verify_stats(planner_correctness(s))
        print(f"s={s} planner={fmt(planner_correctness(s))} keep={fmt(keep)} "
              f"kept_correct={fmt(corr)} false_verified_share={fmt(false_share)} "
              f"verified_but_fails_real={fmt(verified_but_fails_real(s))}")
    ex = omp_examples()
    total = sum(c for _, c, _ in ex)
    print(f"OMP dataset shares = {[fmt(c / total) for _, c, _ in ex]} "
          f"total kept = {fmt(total)}")
    ex, _ = replan_examples()
    total = sum(c for _, c, _ in ex)
    print(f"replan dataset shares = {[fmt(c / total) for _, c, _ in ex]} "
          f"total kept = {fmt(total)}")

    print("\n== 4. Detector quality sweep (OMP mean) ==")
    for detect in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        print(f"detect={fmt(detect)} "
              f"mean={fmt(evaluate(omp_examples(detect=detect))[1])}")
    for fr in (F(0), F(1, 8), F(1, 4), F(1, 2)):
        mean, worst = evaluate(omp_examples(false_reject=fr))[1:]
        print(f"false_reject={fmt(fr)} mean={fmt(mean)} worst={fmt(worst)}")

    print("\n== 5. Many: train layouts 0..N-1, test 0..4 (mean/worst) ==")
    for r in many_scaling():
        print(f"N={r['n']} clone={fmt(r['clone'][0])}/{fmt(r['clone'][1])} "
              f"omp={fmt(r['omp'][0])}/{fmt(r['omp'][1])} "
              f"replan={fmt(r['replan'][0])}/{fmt(r['replan'][1])} "
              f"attempts={fmt(r['replan_attempts'])}")

    print("\n== 6. Optimal planned-attempt allocation vs uniform ==")
    for budget in range(3, 16):
        alloc, best, uniform = allocate_attempts(budget)
        print(f"B={budget:2d} alloc={alloc} mean={fmt(best)} "
              f"uniform={fmt(uniform)}")

    print("\n== 7. Replan blind spot ==")
    for blind in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        ex, attempts = replan_examples(blind=blind)
        print(f"blind={fmt(blind)} mean={fmt(evaluate(ex)[1])} "
              f"expected_attempts={fmt(attempts)}")

    print("\n== 8. Census 81 cells (decay x detect x false_reject x eta) ==")
    for k, v in census_wins().items():
        print(f"{k} = {v}")

    print("\n== 9. Viewpoint memory, embodiment pretraining, denoising ==")
    for memory in (F(1), F(2), F(4)):
        print(f"memory={memory} revisit eta k=0..5: "
              f"{[fmt(revisit_eta(F(1, 16), F(1, 8), k, memory)) for k in range(6)]}")
    for dist in range(5):
        print(f"embodiment distance={dist} prior at 0/100/1000/5000/20000 h: "
              f"{[fmt(embodiment_examples(dist, h)) for h in (0, 100, 1000, 5000, 20000)]}")
    for k in range(1, 9):
        q, fps, eff = denoising_tradeoff(k)
        print(f"denoise k={k} quality={fmt(q)} fps={fmt(fps)} effective={fmt(eff)}")

    print("\n== 10. Closed-loop divergence and optimal refresh (12 steps) ==")
    for every in (None, 2, 3, 4, 6):
        print(f"refresh_every={every} success={fmt(horizon_success(12, refresh_every=every))}")
    for cost in (F(1, 50), F(1, 20), F(1, 10), F(1, 5)):
        value, plan = optimal_refresh(12, refresh_cost=cost)
        print(f"refresh_cost={fmt(cost)} value={fmt(value)} refresh_at={plan}")


if __name__ == "__main__":
    main()
