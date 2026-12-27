"""
Tests for AMES (Algorithm 1) and its tie-consistent variant, from
"An Adaptive and Verifiably Proportional Method for Participatory Budgeting",
by Sonja Kraiczy and Edith Elkind (2023), https://arxiv.org/abs/2310.10215

Programmer: Elnatan Lazar
Date: 2026-12-19
"""

import random
import unittest
from fractions import Fraction

from pabutools.analysis.justifiedrepresentation import is_EJR_approval
from pabutools.election import Cardinality_Sat
from pabutools.election.ballot import ApprovalBallot
from pabutools.election.instance import Instance, Project
from pabutools.election.profile import ApprovalProfile
from pabutools.rules.ames import adaptive_method_of_equal_shares, AMESAllocationDetails
from pabutools.tiebreaking import TieBreakingRule


# ------------------------------------------------------------------ helpers


def make_election(costs, budget, approvals):
    """
    Build an Instance and an ApprovalProfile from simple descriptions.

    costs: dict project-name -> cost;  approvals: list of lists of project names (one per voter).
    Returns (instance, profile, projects) where projects maps a name to its Project.
    """
    projects = {name: Project(name, cost) for name, cost in costs.items()}
    instance = Instance(projects.values(), budget_limit=budget)
    profile = ApprovalProfile(
        [ApprovalBallot([projects[name] for name in ballot]) for ballot in approvals],
        instance=instance,
    )
    return instance, profile, projects


def names(allocation):
    return sorted(p.name for p in allocation)


def numbered_priority():
    """Priority p1 > p2 > ... > p12 (by the number in the name, not lexicographic)."""
    return TieBreakingRule(lambda inst, prof, proj: int(proj.name[1:]))


def payments_of(outcome):
    """The payments of an outcome, with exact Fractions, as {voter: {project: amount}}."""
    assert isinstance(outcome.details, AMESAllocationDetails)
    return {
        i: {p: Fraction(str(v)) for p, v in pay.items() if v > 0}
        for i, pay in outcome.details.payments.items()
    }


def paid(payments, i, p):
    return payments.get(i, {}).get(p, Fraction(0))


def check_equal_shares_solution(instance, profile, outcome):
    """
    Checks that (W, X) is an equal-shares solution (the definitions of Section 2 of the paper):
    every selected project is fully paid, in equal shares, only by voters who approve it;
    nobody pays for an unselected project; and nobody pays more than b/n.
    """
    n = len(profile)
    share = Fraction(str(instance.budget_limit)) / n
    X = payments_of(outcome)
    W = set(outcome)
    assert sum(Fraction(str(p.cost)) for p in W) <= Fraction(str(instance.budget_limit))
    for i in X:
        assert 0 <= i < n
        for p in X[i]:
            assert p in W, f"voter {i} pays for the unselected project {p}"
            assert p in profile[i], f"voter {i} pays for {p} but does not approve it"
        assert sum(X[i].values()) <= share, f"voter {i} pays more than b/n"
    for p in W:
        amounts = [X[i][p] for i in X if p in X[i]]
        assert sum(amounts) == Fraction(str(p.cost)), f"{p} is not fully paid"
        assert len(set(amounts)) == 1, f"{p} is not paid in equal shares"


def can_pay(profile, X, share, i, q):
    """
    The capacity rule of the paper: voter i can pay q if q remains in his wallet,
    or if he currently pays more than q for some project (and gives it up).
    """
    remaining = share - sum(X.get(i, {}).values())
    largest = max(X.get(i, {}).values(), default=Fraction(0))
    return remaining >= q or largest > q


def is_stable(instance, profile, outcome):
    """
    Brute-force stability check: there is no project p and number t, larger than the current
    number of payers of p, such that at least t approvers of p can pay cost(p)/t.
    """
    n = len(profile)
    share = Fraction(str(instance.budget_limit)) / n
    X = payments_of(outcome)
    for p in instance:
        approvers = [i for i in range(n) if p in profile[i]]
        current = sum(1 for i in X if p in X[i])
        for t in range(current + 1, len(approvers) + 1):
            q = Fraction(str(p.cost)) / t
            if sum(1 for i in approvers if can_pay(profile, X, share, i, q)) >= t:
                return False
    return True


def random_election(rng, num_voters, num_projects, max_cost=50, approval_prob=0.4):
    costs = {f"p{k}": rng.randint(1, max_cost) for k in range(1, num_projects + 1)}
    approvals = []
    for _ in range(num_voters):
        ballot = [name for name in costs if rng.random() < approval_prob]
        approvals.append(ballot or [rng.choice(list(costs))])
    budget = rng.randint(max_cost // 2, max_cost * num_projects // 2)
    return costs, budget, approvals


def tie_election(budget):
    return make_election({"p1": 1, "p2": 4, "p3": 2}, budget, [["p1", "p2"], ["p2", "p3"]])


def stage1_large_election():
    """The 30-voter, 12-project example from the run examples (seed 2063)."""
    rng = random.Random(2063)
    project_names = [f"p{k}" for k in range(1, 13)]
    costs = {p: rng.randint(20, 120) for p in project_names}
    popularity = {p: rng.choice([0.15, 0.3, 0.45, 0.6]) for p in project_names}
    approvals = []
    for _ in range(30):
        approvals.append([p for p in project_names if rng.random() < popularity[p]] or [rng.choice(project_names)])
    for p in project_names:
        if not any(p in ballot for ballot in approvals):
            approvals[rng.randint(1, 30) - 1].append(p)
    return costs, approvals


# ------------------------------------------------------------------ examples from the paper


class TestPaperExamples(unittest.TestCase):
    def test_example_1_from_scratch(self):
        costs = {"p1": 6, "p2": 6, "p3": 6, "p4": 7, "p5": 10}
        inst, prof, P = make_election(costs, 35, [list(costs)] * 3)
        outcome = adaptive_method_of_equal_shares(inst, prof)
        self.assertEqual(names(outcome), ["p1", "p2", "p3", "p4", "p5"])
        X = payments_of(outcome)
        for i in range(3):
            self.assertEqual(
                X[i],
                {P["p1"]: 2, P["p2"]: 2, P["p3"]: 2, P["p4"]: Fraction(7, 3), P["p5"]: Fraction(10, 3)},
            )

    def test_running_example_adaptive(self):
        costs = {"p1": 6, "p2": 6, "p3": 6, "p4": 7, "p5": 10}
        inst, prof, P = make_election(costs, 35, [list(costs)] * 3)
        p1, p2, p3, p4 = P["p1"], P["p2"], P["p3"], P["p4"]
        initial_payments = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
        outcome = adaptive_method_of_equal_shares(inst, prof, [p1, p2, p3, p4], initial_payments)
        self.assertEqual(names(outcome), ["p1", "p2", "p3", "p4", "p5"])
        self.assertEqual(payments_of(outcome)[2][p4], Fraction(7, 3))
        check_equal_shares_solution(inst, prof, outcome)
        self.assertTrue(is_stable(inst, prof, outcome))

    def test_ties_from_scratch(self):
        inst5, prof5, _ = tie_election(5)
        self.assertEqual(names(adaptive_method_of_equal_shares(inst5, prof5)), ["p1", "p3"])
        inst6, prof6, _ = tie_election(6)
        self.assertEqual(names(adaptive_method_of_equal_shares(inst6, prof6)), ["p1", "p2"])

    def test_ties_adaptive(self):
        inst5, prof5, _ = tie_election(5)
        out5 = adaptive_method_of_equal_shares(inst5, prof5)
        inst6, prof6, _ = tie_election(6)
        # Plain AMES: (W, X) for b=5 is already stable for b=6, so nothing changes.
        plain = adaptive_method_of_equal_shares(inst6, prof6, out5, out5.details.payments)
        self.assertEqual(names(plain), ["p1", "p3"])
        # Tie-consistent AMES: voter 1 gives up p3 (same price, lower priority) for p2.
        tc = adaptive_method_of_equal_shares(inst6, prof6, out5, out5.details.payments, tie_consistent=True)
        self.assertEqual(names(tc), ["p1", "p2"])


# ------------------------------------------------------------------ edge cases


class TestEdgeCases(unittest.TestCase):
    def assert_empty_outcome(self, outcome):
        """Nothing is selected, and the payments certificate is returned and empty."""
        self.assertEqual(list(outcome), [])
        self.assertEqual(payments_of(outcome), {})

    def test_empty_profile(self):
        inst, prof, _ = make_election({"p1": 1}, 10, [])
        self.assert_empty_outcome(adaptive_method_of_equal_shares(inst, prof))

    def test_no_projects(self):
        inst, prof, _ = make_election({}, 10, [[], []])
        self.assert_empty_outcome(adaptive_method_of_equal_shares(inst, prof))

    def test_zero_budget(self):
        inst, prof, _ = make_election({"p1": 1, "p2": 2}, 0, [["p1"], ["p1", "p2"]])
        self.assert_empty_outcome(adaptive_method_of_equal_shares(inst, prof))

    def test_single_voter_affordable(self):
        inst, prof, P = make_election({"p1": 3}, 5, [["p1"]])
        outcome = adaptive_method_of_equal_shares(inst, prof)
        self.assertEqual(names(outcome), ["p1"])
        self.assertEqual(payments_of(outcome)[0], {P["p1"]: 3})

    def test_single_voter_too_expensive(self):
        inst, prof, _ = make_election({"p1": 7}, 5, [["p1"]])
        self.assert_empty_outcome(adaptive_method_of_equal_shares(inst, prof))

    def test_project_without_approvers_is_never_selected(self):
        inst, prof, _ = make_election({"p1": 1, "p2": 1}, 100, [["p1"], ["p1"]])
        self.assertEqual(names(adaptive_method_of_equal_shares(inst, prof)), ["p1"])

    def test_not_exhaustive(self):
        inst, prof, _ = make_election({"p1": 4, "p2": 6}, 10, [["p1"], ["p2"]])
        self.assertEqual(names(adaptive_method_of_equal_shares(inst, prof)), ["p1"])

    def test_cheaper_per_voter_wins(self):
        # p2 costs more but has two payers: 2 per voter < 3 per voter for p1.
        inst, prof, _ = make_election({"p1": 3, "p2": 4}, 8, [["p1", "p2"], ["p2"]])
        self.assertEqual(names(adaptive_method_of_equal_shares(inst, prof)), ["p2"])

    def test_removal_of_two_projects(self):
        inst, prof, P = make_election({"p1": 5, "p2": 5, "p3": 4}, 10, [["p1", "p3"], ["p2", "p3"]])
        outcome = adaptive_method_of_equal_shares(
            inst, prof, [P["p1"], P["p2"]], {0: {P["p1"]: 5}, 1: {P["p2"]: 5}}
        )
        self.assertEqual(names(outcome), ["p3"])
        self.assertEqual(payments_of(outcome), {0: {P["p3"]: 2}, 1: {P["p3"]: 2}})

    def test_removal_with_equal_maximal_payments(self):
        # Both voters pay 2 for q1 and 2 for q2; p costs 2 (1 each). Each voter gives up the
        # lowest-priority project among his maximal payments: q2 (priority q1 > q2 > p).
        inst, prof, P = make_election({"q1": 4, "q2": 4, "p": 2}, 8, [["q1", "q2", "p"]] * 2)
        priority = TieBreakingRule(lambda inst_, prof_, proj: ["q1", "q2", "p"].index(proj.name))
        initial = {0: {P["q1"]: 2, P["q2"]: 2}, 1: {P["q1"]: 2, P["q2"]: 2}}
        outcome = adaptive_method_of_equal_shares(
            inst, prof, [P["q1"], P["q2"]], initial, tie_breaking=priority
        )
        self.assertEqual(names(outcome), ["p", "q1"])

    def test_stable_input_is_returned_unchanged(self):
        costs = {"p1": 6, "p2": 6, "p3": 6, "p4": 7, "p5": 10}
        inst, prof, _ = make_election(costs, 35, [list(costs)] * 3)
        first = adaptive_method_of_equal_shares(inst, prof)
        second = adaptive_method_of_equal_shares(inst, prof, first, first.details.payments)
        self.assertEqual(names(second), names(first))
        self.assertEqual(payments_of(second), payments_of(first))

    def test_adaptive_budget_increase_completes_the_budget(self):
        inst10, prof10, _ = make_election({"p1": 4, "p2": 6}, 10, [["p1"], ["p2"]])
        out10 = adaptive_method_of_equal_shares(inst10, prof10)
        inst12, prof12, _ = make_election({"p1": 4, "p2": 6}, 12, [["p1"], ["p2"]])
        out12 = adaptive_method_of_equal_shares(inst12, prof12, out10, out10.details.payments)
        self.assertEqual(names(out12), ["p1", "p2"])

    def test_poor_case_adaptive(self):
        costs = {"p1": 12, "p2": 5, "p3": 5, "p4": 5}
        approvals = [["p1", "p2"], ["p1", "p3"], ["p1", "p4"]]
        inst24, prof24, _ = make_election(costs, 24, approvals)
        out24 = adaptive_method_of_equal_shares(inst24, prof24)
        self.assertEqual(names(out24), ["p1"])
        inst27, prof27, _ = make_election(costs, 27, approvals)
        out27 = adaptive_method_of_equal_shares(inst27, prof27, out24, out24.details.payments)
        self.assertEqual(names(out27), ["p1", "p2", "p3", "p4"])


# ------------------------------------------------------------------ invalid input


class TestInvalidInput(unittest.TestCase):
    def setUp(self):
        self.inst, self.prof, self.P = make_election({"p1": 4, "p2": 6}, 10, [["p1", "p2"], ["p1", "p2"]])

    def test_initial_over_budget(self):
        P = self.P
        with self.assertRaises(ValueError):  # voter 0 pays 6 > b/n = 5
            adaptive_method_of_equal_shares(self.inst, self.prof, [P["p2"]], {0: {P["p2"]: 6}})

    def test_initial_not_fully_paid(self):
        P = self.P
        with self.assertRaises(ValueError):
            adaptive_method_of_equal_shares(self.inst, self.prof, [P["p2"]], {0: {P["p2"]: 3}})

    def test_initial_unequal_shares(self):
        P = self.P
        with self.assertRaises(ValueError):
            adaptive_method_of_equal_shares(
                self.inst, self.prof, [P["p1"]], {0: {P["p1"]: 1}, 1: {P["p1"]: 3}}
            )

    def test_initial_pays_unselected(self):
        P = self.P
        with self.assertRaises(ValueError):
            adaptive_method_of_equal_shares(self.inst, self.prof, [], {0: {P["p1"]: 2}, 1: {P["p1"]: 2}})

    def test_initial_pays_unapproved(self):
        inst, prof, P = make_election({"p1": 4, "p2": 4}, 10, [["p1"], ["p2"]])
        with self.assertRaises(ValueError):
            adaptive_method_of_equal_shares(inst, prof, [P["p1"]], {0: {P["p1"]: 2}, 1: {P["p1"]: 2}})


# ------------------------------------------------------------------ large inputs


class TestLargeInputs(unittest.TestCase):
    def test_large_example_from_scratch(self):
        costs, approvals = stage1_large_election()
        inst, prof, _ = make_election(costs, 660, approvals)
        outcome = adaptive_method_of_equal_shares(inst, prof, tie_breaking=numbered_priority())
        self.assertEqual(names(outcome), sorted(["p1", "p2", "p4", "p7", "p8", "p9", "p10", "p11"]))
        check_equal_shares_solution(inst, prof, outcome)
        self.assertTrue(is_stable(inst, prof, outcome))

    def test_large_example_adaptive(self):
        costs, approvals = stage1_large_election()
        inst660, prof660, _ = make_election(costs, 660, approvals)
        out660 = adaptive_method_of_equal_shares(inst660, prof660, tie_breaking=numbered_priority())
        inst690, prof690, _ = make_election(costs, 690, approvals)
        expected = sorted(["p2", "p3", "p4", "p7", "p8", "p9", "p10", "p11"])
        adapted = adaptive_method_of_equal_shares(
            inst690, prof690, out660, out660.details.payments, tie_breaking=numbered_priority()
        )
        self.assertEqual(names(adapted), expected)  # p3 enters, voter 16 gives up p1
        scratch = adaptive_method_of_equal_shares(inst690, prof690, tie_breaking=numbered_priority())
        self.assertEqual(names(scratch), expected)

    def test_large_random_instance(self):
        rng = random.Random(7063510)
        costs, budget, approvals = random_election(rng, num_voters=200, num_projects=40, max_cost=100)
        inst, prof, _ = make_election(costs, budget, approvals)
        outcome = adaptive_method_of_equal_shares(inst, prof)
        check_equal_shares_solution(inst, prof, outcome)
        self.assertTrue(is_stable(inst, prof, outcome))

    def test_large_unanimous_instance(self):
        # 100 voters approve all 20 projects of cost 10, b = 150: exactly 15 projects are bought.
        costs = {f"p{k}": 10 for k in range(1, 21)}
        inst, prof, _ = make_election(costs, 150, [list(costs)] * 100)
        outcome = adaptive_method_of_equal_shares(inst, prof, tie_breaking=numbered_priority())
        self.assertEqual(names(outcome), sorted(f"p{k}" for k in range(1, 16)))


# ------------------------------------------------------------------ random inputs: properties


class TestRandomInputs(unittest.TestCase):
    def test_outcome_is_a_stable_equal_shares_solution(self):
        for seed in range(30):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                costs, budget, approvals = random_election(
                    rng, num_voters=rng.randint(1, 12), num_projects=rng.randint(1, 8)
                )
                inst, prof, _ = make_election(costs, budget, approvals)
                for tie_consistent in (False, True):
                    outcome = adaptive_method_of_equal_shares(inst, prof, tie_consistent=tie_consistent)
                    check_equal_shares_solution(inst, prof, outcome)
                    self.assertTrue(is_stable(inst, prof, outcome))

    def test_outcome_satisfies_ejr(self):
        # EJR is checked by brute force with the existing pabutools function (Theorem 1 of the paper).
        # Only instances where EJR says something are used: the empty outcome must violate EJR there.
        for seed in range(20):
            with self.subTest(seed=seed):
                rng = random.Random(1000 + seed)
                while True:
                    costs, budget, approvals = random_election(
                        rng, num_voters=rng.randint(2, 8), num_projects=rng.randint(2, 6)
                    )
                    inst, prof, _ = make_election(costs, budget, approvals)
                    if not is_EJR_approval(inst, prof, Cardinality_Sat, []):
                        break
                outcome = adaptive_method_of_equal_shares(inst, prof)
                self.assertTrue(is_EJR_approval(inst, prof, Cardinality_Sat, outcome))

    def test_adaptive_run_keeps_properties(self):
        # Continuing from the outcome for a smaller budget still gives a stable equal-shares solution, with EJR.
        for seed in range(20):
            with self.subTest(seed=seed):
                rng = random.Random(2000 + seed)
                costs, budget, approvals = random_election(
                    rng, num_voters=rng.randint(2, 8), num_projects=rng.randint(2, 6)
                )
                inst, prof, _ = make_election(costs, budget, approvals)
                previous = adaptive_method_of_equal_shares(inst, prof)
                bigger_inst, bigger_prof, _ = make_election(costs, budget + rng.randint(1, 30), approvals)
                outcome = adaptive_method_of_equal_shares(
                    bigger_inst, bigger_prof, previous, previous.details.payments
                )
                check_equal_shares_solution(bigger_inst, bigger_prof, outcome)
                self.assertTrue(is_stable(bigger_inst, bigger_prof, outcome))
                self.assertTrue(is_EJR_approval(bigger_inst, bigger_prof, Cardinality_Sat, outcome))

    def test_tie_consistent_adaptive_equals_from_scratch(self):
        # Section 4.1: tie-consistent AMES from the outcome for b gives the same outcome as a run from scratch for b'.
        for seed in range(20):
            with self.subTest(seed=seed):
                rng = random.Random(3000 + seed)
                costs, budget, approvals = random_election(
                    rng, num_voters=rng.randint(2, 10), num_projects=rng.randint(2, 7)
                )
                inst, prof, _ = make_election(costs, budget, approvals)
                previous = adaptive_method_of_equal_shares(inst, prof, tie_consistent=True)
                bigger_inst, bigger_prof, _ = make_election(costs, budget + rng.randint(1, 30), approvals)
                adapted = adaptive_method_of_equal_shares(
                    bigger_inst, bigger_prof, previous, previous.details.payments, tie_consistent=True
                )
                scratch = adaptive_method_of_equal_shares(bigger_inst, bigger_prof, tie_consistent=True)
                self.assertEqual(names(adapted), names(scratch))


if __name__ == "__main__":
    unittest.main()
