"""
An implementation of the algorithms in:
"An Adaptive and Verifiably Proportional Method for Participatory Budgeting",
by Sonja Kraiczy and Edith Elkind (2023), https://arxiv.org/abs/2310.10215

Programmer: Elnatan Lazar
Date: 2026-12-19
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from pabutools.election.instance import Instance, Project
from pabutools.election.profile import AbstractApprovalProfile
from pabutools.rules.budgetallocation import BudgetAllocation, AllocationDetails
from pabutools.tiebreaking import TieBreakingRule
from pabutools.utils import Numeric

logger = logging.getLogger(__name__)


class AMESAllocationDetails(AllocationDetails):
    """
    Details of an AMES run: the payments that come together with the outcome.

    The payments are the "certificate" of the paper: with them, anyone can check
    quickly that the outcome is stable, and therefore satisfies EJR.

    Attributes
    ----------
        payments : dict[int, dict[Project, Numeric]]
            payments[i][p] = the amount that voter i (the index of the ballot in the
            profile) pays for project p. Only positive payments are stored.
    """

    def __init__(self, payments: dict[int, dict[Project, Numeric]] | None = None):
        super().__init__()
        if payments is not None:
            self.payments = payments
        else:
            self.payments = {}

    def __repr__(self):
        return f"AMESAllocationDetails[payments={self.payments}]"


def adaptive_method_of_equal_shares(
    instance: Instance,
    profile: AbstractApprovalProfile,
    initial_budget_allocation: Iterable[Project] | None = None,
    initial_payments: dict[int, dict[Project, Numeric]] | None = None,
    tie_breaking: TieBreakingRule | None = None,
    tie_consistent: bool = False,
) -> BudgetAllocation:
    """
    Algorithm 1: AMES (Adaptive Method of Equal Shares) for approval ballots.

    Starting from an equal-shares solution (empty, or the outcome for a previous budget),
    repeatedly funds the project that can be bought at the lowest price per voter, letting
    voters give up a more expensive project for it, until the solution is stable.
    A stable solution satisfies EJR, and the returned payments allow to verify it quickly.

    (בעברית: האלגוריתם מתחיל מפתרון חלקים-שווים, וכל עוד הפתרון לא יציב הוא מממן את
    הפרויקט שאפשר לקנות במחיר-לראש הנמוך ביותר. מצביע יכול לשלם q אם נשאר לו q בארנק,
    או אם הוא משלם כרגע יותר מ-q על פרויקט אחר - ואז הוא מוותר על הפרויקט ההוא.)

    Every voter has a virtual wallet of ``instance.budget_limit / n``. A project is funded by
    t of its approvers, each paying ``cost / t``.

    Parameters
    ----------
        instance : :py:class:`~pabutools.election.instance.Instance`
            The instance: the projects with their costs and the budget limit b.
        profile : :py:class:`~pabutools.election.profile.approvalprofile.AbstractApprovalProfile`
            The approval profile, one ballot per voter. Voter i is ``profile[i]``.
        initial_budget_allocation : Iterable[:py:class:`~pabutools.election.instance.Project`], optional
            The projects of the initial solution W, e.g. the outcome of AMES for a smaller budget.
            Defaults to the empty allocation (a run "from scratch").
        initial_payments : dict[int, dict[:py:class:`~pabutools.election.instance.Project`], Numeric], optional
            The payments X of the initial solution: initial_payments[i][p] = what voter i pays for p.
            Must form an equal-shares solution together with ``initial_budget_allocation``
            (every selected project fully paid in equal shares by its approvers, no voter pays more
            than b/n). Defaults to no payments.
        tie_breaking : :py:class:`~pabutools.tiebreaking.TieBreakingRule`, optional
            Defines the fixed priority order over the projects, used to break ties between
            projects with the same price, and (with ``tie_consistent``) to decide which project a
            voter gives up. Defaults to the lexicographic order of the project names.
        tie_consistent : bool, optional
            If True, runs the tie-consistent variant of AMES (Section 4.1 of the paper): a voter may
            also give up a project with the same price if it has a lower priority. With it,
            continuing from the outcome of a smaller budget gives the same outcome as a run from
            scratch. Defaults to False.

    Returns
    -------
        :py:class:`~pabutools.rules.budgetallocation.BudgetAllocation`
            The selected projects W of a stable equal-shares solution. The
            :py:attr:`~pabutools.rules.budgetallocation.BudgetAllocation.details` attribute is an
            :py:class:`AMESAllocationDetails` holding the payments X.

    Raises
    ------
        ValueError
            If the initial solution is not an equal-shares solution (a selected project is not
            fully paid, payments are not equal, a voter pays for a project he does not approve or
            that is not selected, or a voter pays more than b/n).

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot

    Example 1 (Example 1 of the paper): three voters approve all five projects, b = 35.
    Each voter has 35/3. The projects are bought one by one, each paid equally by all three.

    >>> p1, p2, p3, p4, p5 = Project("p1", 6), Project("p2", 6), Project("p3", 6), Project("p4", 7), Project("p5", 10)
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)
    >>> outcome = adaptive_method_of_equal_shares(inst, prof)
    >>> sorted(p.name for p in outcome)
    ['p1', 'p2', 'p3', 'p4', 'p5']
    >>> [str(outcome.details.payments[0][p]) for p in (p1, p2, p3, p4, p5)]
    ['2', '2', '2', '7/3', '10/3']

    Example 2 (the running example of Section 4): the same election, starting from a weakly
    stable solution in which voters 0,1 pay 3 each for p1,p2,p3 and voter 2 pays 7 for p4.
    p1,p2,p3 become cheaper (2 each with 3 payers); voter 2 gives up p4 to pay for p3,
    and then p4 and p5 are funded by all three voters.

    >>> initial = [p1, p2, p3, p4]
    >>> payments = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> outcome = adaptive_method_of_equal_shares(inst, prof, initial, payments)
    >>> sorted(p.name for p in outcome)
    ['p1', 'p2', 'p3', 'p4', 'p5']
    >>> str(outcome.details.payments[2][p4])
    '7/3'

    Example 3 (Example 4.1 of the paper, ties): voter 0 approves {a, b}, voter 1 approves {b, c}.

    >>> a, b, c = Project("a", 1), Project("b", 4), Project("c", 2)
    >>> inst5 = Instance([a, b, c], budget_limit=5)
    >>> prof5 = ApprovalProfile([ApprovalBallot([a, b]), ApprovalBallot([b, c])], instance=inst5)
    >>> out5 = adaptive_method_of_equal_shares(inst5, prof5)
    >>> sorted(p.name for p in out5)
    ['a', 'c']

    With b = 6 from scratch, b is bought by both voters (2 each):

    >>> inst6 = Instance([a, b, c], budget_limit=6)
    >>> prof6 = ApprovalProfile([ApprovalBallot([a, b]), ApprovalBallot([b, c])], instance=inst6)
    >>> sorted(p.name for p in adaptive_method_of_equal_shares(inst6, prof6))
    ['a', 'b']

    Continuing from the outcome for b = 5 gives a different (but still stable) outcome,
    because voter 1 pays exactly 2 for c, the same as the price of b:

    >>> out = adaptive_method_of_equal_shares(inst6, prof6, out5, out5.details.payments)
    >>> sorted(p.name for p in out)
    ['a', 'c']

    The tie-consistent variant lets voter 1 give up c (lower priority than b), and returns
    the same outcome as the run from scratch:

    >>> out = adaptive_method_of_equal_shares(inst6, prof6, out5, out5.details.payments, tie_consistent=True)
    >>> sorted(p.name for p in out)
    ['a', 'b']

    Example 4: a single voter cannot afford the only project (cost 7 > b = 5).

    >>> q = Project("q", 7)
    >>> inst1 = Instance([q], budget_limit=5)
    >>> prof1 = ApprovalProfile([ApprovalBallot([q])], instance=inst1)
    >>> list(adaptive_method_of_equal_shares(inst1, prof1))
    []

    Example 5: AMES is not always exhaustive. Each voter has 5; voter 0 buys x (cost 4),
    voter 1 cannot buy y (cost 6) alone, so 6 units of the budget remain.

    >>> x, y = Project("x", 4), Project("y", 6)
    >>> inst2 = Instance([x, y], budget_limit=10)
    >>> prof2 = ApprovalProfile([ApprovalBallot([x]), ApprovalBallot([y])], instance=inst2)
    >>> sorted(p.name for p in adaptive_method_of_equal_shares(inst2, prof2))
    ['x']

    Example 6: two voters give up two different projects for one cheaper project.
    Initially voter 0 pays 5 for p1 and voter 1 pays 5 for p2. Together they can buy
    p3 (cost 4) for 2 each, so both p1 and p2 are removed.

    >>> r1, r2, r3 = Project("p1", 5), Project("p2", 5), Project("p3", 4)
    >>> instm = Instance([r1, r2, r3], budget_limit=10)
    >>> profm = ApprovalProfile([ApprovalBallot([r1, r3]), ApprovalBallot([r2, r3])], instance=instm)
    >>> out = adaptive_method_of_equal_shares(instm, profm, [r1, r2], {0: {r1: 5}, 1: {r2: 5}})
    >>> sorted(p.name for p in out)
    ['p3']
    >>> {i: {p.name: str(v) for p, v in out.details.payments[i].items()} for i in (0, 1)}
    {0: {'p3': '2'}, 1: {'p3': '2'}}
    """
    return BudgetAllocation()  # Empty implementation
