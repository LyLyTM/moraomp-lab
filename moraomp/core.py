"""Exact rational model of One -> Many -> Photorealistic (OMP) data scaling.

Inspired by the abstract of MoRA-World (arXiv:2612.40964).  This is a
self-contained formalisation, not a reproduction of the paper's system
or numbers.  Everything is computed with fractions.Fraction; there is
no Monte-Carlo anywhere.

Model
-----
Layouts are indexed by their shift s = 0, 1, 2, ... from the single
demonstrated layout.  A coding-agent task program plans a trajectory
for layout s that is physically correct with probability

    a(s) = a0 * decay**s          (a0 = 7/8, decay = 3/4 by default)

A training set is a list of examples (layout, count, correctness),
where count may be fractional (an expected count after filtering) and
correctness is the probability that the example teaches the right
action.  A policy trained on the set succeeds on test layout t with

    P(t) = (w0*c0 + sum_s count_s * kernel**|s-t| * correctness_s)
           / (w0 + sum_s count_s * kernel**|s-t|)

with an untrained prior pseudo-example (w0 = 1/2, c0 = 1/4) and a
generalisation kernel (1/2 per unit shift).  More data dilutes the
prior, nearby layouts help more than far ones, and contaminated
examples drag the policy down -- the three forces OMP has to balance.

Strategies
----------
demo        one correct example at layout 0 only.
clone       one unverified planned trajectory per layout.
omp         verify each trajectory in simulation (detection rate d for
            incorrect trajectories, false-reject rate f for correct
            ones), keep survivors, then render observations; rendering
            flips the taught action with probability eta (head/wrist
            desync, forgotten detail on revisit).
omp_replan  up to R planning attempts per layout, stopping at the
            first verified trajectory; feedback improves planner
            correctness geometrically unless a blind spot caps it.
oracle      one correct example per layout, no render noise.
"""

from fractions import Fraction
from itertools import product

F = Fraction

A0 = F(7, 8)
DECAY = F(3, 4)
DETECT = F(3, 4)
FALSE_REJECT = F(1, 8)
ETA = F(1, 8)
KERNEL = F(1, 2)
PRIOR_WEIGHT = F(1, 2)
PRIOR_CORRECT = F(1, 4)
LAYOUTS = tuple(range(5))


def planner_correctness(s, a0=A0, decay=DECAY):
    """Probability the task program's trajectory for layout s is correct."""
    return a0 * decay ** s


def verify_stats(a, detect=DETECT, false_reject=FALSE_REJECT):
    """Filtering one planned trajectory through the simulator.

    Returns (keep_probability, correctness_of_kept, false_verified_share).
    """
    keep = a * (1 - false_reject) + (1 - a) * (1 - detect)
    kept_correct = a * (1 - false_reject) / keep if keep else F(0)
    false_share = (1 - a) * (1 - detect) / keep if keep else F(0)
    return keep, kept_correct, false_share


def render_flip(correctness, eta=ETA):
    """Rendered observation teaches the flipped action with prob. eta."""
    return (1 - eta) * correctness + eta * (1 - correctness)


def demo_examples():
    return [(0, F(1), F(1))]


def clone_examples(layouts=LAYOUTS, a0=A0, decay=DECAY):
    return [(s, F(1), planner_correctness(s, a0, decay)) for s in layouts]


def omp_examples(layouts=LAYOUTS, a0=A0, decay=DECAY, detect=DETECT,
                 false_reject=FALSE_REJECT, eta=ETA):
    out = []
    for s in layouts:
        keep, corr, _ = verify_stats(planner_correctness(s, a0, decay),
                                     detect, false_reject)
        out.append((s, keep, render_flip(corr, eta)))
    return out


def replan_examples(layouts=LAYOUTS, attempts=3, a0=A0, decay=DECAY,
                    detect=DETECT, false_reject=FALSE_REJECT, eta=ETA,
                    improve=F(2, 3), blind=F(0)):
    """OMP with replanning after failure.

    Attempt r (0-based) has planner correctness
        a_r = (1-blind) * (1 - (1-a) * improve**r) + blind * a/2,
    i.e. feedback closes the gap geometrically, but with probability
    ``blind`` the planner has a systematic blind spot on this layout
    and feedback never lifts it above a/2.  Planning stops at the
    first verified trajectory.  Returns (examples, expected_attempts).
    """
    out = []
    total_attempts = F(0)
    for s in layouts:
        a = planner_correctness(s, a0, decay)
        p_not_kept = F(1)
        count = F(0)
        correct_mass = F(0)
        for r in range(attempts):
            a_r = (1 - blind) * (1 - (1 - a) * improve ** r) + blind * a / 2
            keep, corr, _ = verify_stats(a_r, detect, false_reject)
            total_attempts += p_not_kept
            count += p_not_kept * keep
            correct_mass += p_not_kept * keep * corr
            p_not_kept *= 1 - keep
        corr = correct_mass / count if count else F(0)
        out.append((s, count, render_flip(corr, eta)))
    return out, total_attempts


def oracle_examples(layouts=LAYOUTS):
    return [(s, F(1), F(1)) for s in layouts]


def policy_success(examples, t, kernel=KERNEL,
                   prior_weight=PRIOR_WEIGHT, prior_correct=PRIOR_CORRECT):
    num = prior_weight * prior_correct
    den = prior_weight
    for s, count, corr in examples:
        w = count * kernel ** abs(s - t)
        num += w * corr
        den += w
    return num / den


def evaluate(examples, layouts=LAYOUTS):
    """(per-layout success list, mean, worst) on the test layouts."""
    per = [policy_success(examples, t) for t in layouts]
    return per, sum(per) / len(per), min(per)


def strategy_table(eta=ETA, detect=DETECT, false_reject=FALSE_REJECT,
                   decay=DECAY):
    replan, attempts = replan_examples(eta=eta, detect=detect,
                                       false_reject=false_reject,
                                       decay=decay)
    rows = {}
    for name, ex in [
        ("demo", demo_examples()),
        ("clone", clone_examples(decay=decay)),
        ("omp", omp_examples(eta=eta, detect=detect,
                             false_reject=false_reject, decay=decay)),
        ("omp_replan3", replan),
        ("oracle", oracle_examples()),
    ]:
        per, mean, worst = evaluate(ex)
        rows[name] = {"per": per, "mean": mean, "worst": worst,
                      "examples": ex}
    rows["omp_replan3"]["expected_attempts"] = attempts
    return rows


def eta_crossing(target_mean, detect=DETECT, false_reject=FALSE_REJECT,
                 decay=DECAY):
    """Exact eta where OMP mean success equals target_mean.

    OMP mean is affine in eta (render_flip is), so two evaluations
    pin the line exactly.
    """
    m0 = evaluate(omp_examples(eta=F(0), detect=detect,
                               false_reject=false_reject, decay=decay))[1]
    m1 = evaluate(omp_examples(eta=F(1), detect=detect,
                               false_reject=false_reject, decay=decay))[1]
    if m0 == m1:
        return None
    return (m0 - target_mean) / (m0 - m1)


def combined_eta(head, wrist):
    """Either view desyncing corrupts the pairing."""
    return 1 - (1 - head) * (1 - wrist)


def revisit_eta(eta, forget, revisits, memory=F(1)):
    """Render noise after revisiting a scene ``revisits`` times.

    Each revisit forgets scene detail with probability forget/memory;
    memory > 1 models a 3D viewpoint memory that slows forgetting.
    """
    phi = forget / memory
    return 1 - (1 - eta) * (1 - phi) ** revisits


def census_wins():
    """81-cell census over (decay, detect, false_reject, eta)."""
    counts = {"omp_beats_clone": 0, "omp_beats_demo": 0,
              "clone_beats_demo_mean": 0, "clone_beats_demo_worst": 0,
              "replan_beats_omp": 0, "cells": 0}
    for decay, detect, fr, eta in product(
            [F(1, 2), F(3, 4), F(7, 8)],
            [F(1, 4), F(1, 2), F(3, 4)],
            [F(0), F(1, 8), F(1, 4)],
            [F(0), F(1, 8), F(1, 4)]):
        rows = strategy_table(eta=eta, detect=detect,
                              false_reject=fr, decay=decay)
        counts["cells"] += 1
        if rows["omp"]["mean"] > rows["clone"]["mean"]:
            counts["omp_beats_clone"] += 1
        if rows["omp"]["mean"] > rows["demo"]["mean"]:
            counts["omp_beats_demo"] += 1
        if rows["clone"]["mean"] > rows["demo"]["mean"]:
            counts["clone_beats_demo_mean"] += 1
        if rows["clone"]["worst"] > rows["demo"]["worst"]:
            counts["clone_beats_demo_worst"] += 1
        if rows["omp_replan3"]["mean"] > rows["omp"]["mean"]:
            counts["replan_beats_omp"] += 1
    return counts


def allocate_attempts(budget, layouts=LAYOUTS, eta=ETA):
    """Brute-force optimal planned-attempt allocation under a budget.

    Each layout gets 0..3 planned attempts (0 = no example, 1 = plain
    OMP, 2-3 = replanning).  Cost is planned attempts.  Returns
    (best_allocation, best_mean, uniform_mean) where uniform spreads
    the budget as evenly as possible from layout 0 upward.
    """
    per_layout = {}
    for s in layouts:
        per_layout[s] = {}
        for r in range(4):
            if r == 0:
                per_layout[s][r] = None
            else:
                ex, _ = replan_examples(layouts=(s,), attempts=r, eta=eta)
                per_layout[s][r] = ex[0]

    def mean_of(alloc):
        ex = [per_layout[s][r] for s, r in zip(layouts, alloc) if r]
        return evaluate(ex, layouts)[1]

    best_alloc, best_mean = None, F(-1)
    for alloc in product(range(4), repeat=len(layouts)):
        if sum(alloc) > budget:
            continue
        m = mean_of(alloc)
        if m > best_mean:
            best_alloc, best_mean = alloc, m
    uniform = [0] * len(layouts)
    left = budget
    i = 0
    while left > 0 and any(u < 3 for u in uniform):
        if uniform[i % len(layouts)] < 3:
            uniform[i % len(layouts)] += 1
            left -= 1
        i += 1
    return best_alloc, best_mean, mean_of(tuple(uniform))


def many_scaling(max_layouts=9, eta=ETA):
    """Train on layouts 0..N-1, test fixed on 0..4.  Rows per N."""
    rows = []
    for n in range(1, max_layouts + 1):
        layouts = tuple(range(n))
        replan, attempts = replan_examples(layouts=layouts, eta=eta)
        rows.append({
            "n": n,
            "clone": evaluate(clone_examples(layouts))[1:],
            "omp": evaluate(omp_examples(layouts, eta=eta))[1:],
            "replan": evaluate(replan)[1:],
            "replan_attempts": attempts,
        })
    return rows


def embodiment_examples(distance, hours, transfer=F(3, 4)):
    """Pretraining prior from shared cross-embodiment video.

    ``hours`` of manipulation video from an embodiment at the given
    distance lifts the prior correctness toward a ceiling, saturating
    in hours and decaying in distance.  Returns the lifted prior.
    """
    saturation = F(hours) / (F(hours) + 1000)
    lift = (F(3, 4) - PRIOR_CORRECT) * saturation * transfer ** distance
    return PRIOR_CORRECT + lift


def verified_but_fails_real(s, detect=DETECT, false_reject=FALSE_REJECT,
                            eta=ETA, physics_gap=F(1, 8)):
    """P(real action wrong | trajectory verified in sim) at layout s.

    A kept trajectory can be wrong because verification missed it,
    because the physics engine disagrees with reality (gap), or
    because rendering flipped the taught action (eta).
    """
    a = planner_correctness(s)
    _, corr, _ = verify_stats(a, detect, false_reject)
    real_correct = corr * (1 - physics_gap)
    taught_correct = render_flip(real_correct, eta)
    return 1 - taught_correct


def horizon_success(steps, delta=F(1, 16), refresh_every=None):
    """Closed-loop success when the policy acts on rendered views.

    Divergence between rendered view and physics state grows with the
    age of the last refresh: a step at age k succeeds with
    probability 1 - (1 - (1-delta)**k)/2.  Refreshing (re-render from
    the true state / replan) resets the age.
    """
    p = F(1)
    age = 0
    for _ in range(steps):
        p *= 1 - (1 - (1 - delta) ** age) / 2
        age += 1
        if refresh_every and age >= refresh_every:
            age = 0
    return p


def optimal_refresh(steps, delta=F(1, 16), refresh_cost=F(1, 50)):
    """DP over (step, age): maximise success with a multiplicative
    penalty (1 - refresh_cost) per refresh.

    Returns (best_value, refresh_steps_tuple), computed by backward
    induction on (remaining steps, age).
    """
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def best(remaining, age):
        if remaining == 0:
            return F(1), ()
        step_p = 1 - (1 - (1 - delta) ** age) / 2
        # continue without refreshing
        val, plan = best(remaining - 1, age + 1)
        best_val, best_plan = step_p * val, plan
        # refresh before this step (only useful if age > 0)
        if age > 0:
            val2, plan2 = best(remaining - 1, 1)
            cand = (1 - refresh_cost) * F(1) * val2
            if cand > best_val:
                step_index = steps - remaining
                best_val, best_plan = cand, (step_index,) + plan2
        return best_val, best_plan

    return best(steps, 0)


def denoising_tradeoff(steps_k, stale=F(1, 16)):
    """Quality vs staleness for k denoising steps per video chunk.

    Render quality q(k) = 1 - (1/2)**k; fps calibrated so k=4 gives
    24 fps (fps = 96/k).  Acting on a chunk that took k steps makes
    the observation stale: timeliness factor (1-stale)**k.
    Returns (quality, fps, effective).
    """
    quality = 1 - F(1, 2) ** steps_k
    fps = F(96, steps_k)
    effective = quality * (1 - stale) ** steps_k
    return quality, fps, effective


def expected_resets(success_p, wanted):
    """Expected real-robot trials (resets) to collect ``wanted``
    successful demonstrations at per-trial success probability p."""
    return F(wanted) / success_p
