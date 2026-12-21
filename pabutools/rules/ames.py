"""
An implementation of the algorithms in:
"An Adaptive and Verifiably Proportional Method for Participatory Budgeting",
by Sonja Kraiczy and Edith Elkind (2023), https://arxiv.org/abs/2310.10215

Programmer: Elnatan Lazar
Date: 2026-12-19

Notation (paper -> code)
------------------------
    N = {0, ..., n-1}     the voters. Voter i is ``profile[i]``; A_i (the projects i approves) is ``profile[i]``.
    P, cost(p), b         ``instance``, ``p.cost``, ``instance.budget_limit``.
    b/n                   the virtual wallet of every voter.
    W                     ``selected``: the set of selected projects.
    X = (x_{i,p})         ``payments``: payments[i][p] = x_{i,p}, the load of voter i on project p.
                          Only positive loads are stored.
    X_i                   the total load of voter i;  b/n - X_i is ``remaining_budgets[i]``.
    N_p(X)                ``calculate_payers``: the voters with a positive load on p.
    z_i                   the largest load of voter i on a selected project.
    kappa_i(X)            the capacity of voter i, equation (4): max{z_i - epsilon, b/n - X_i}.
                          ``can_afford`` checks kappa_i(X) >= q.
    kappa_{i,p}(X)        the project-dependent capacity of the tie-consistent variant (Section 4.1);
                          ``can_afford`` with a ``priority`` order.
    t_p                   ``calculate_t_p``: Line 6 of Algorithm 1.
    p*, pi*               ``find_best_project``: Lines 4-9 of Algorithm 1.
    S                     ``calculate_the_set_S``: Line 11 of Algorithm 1.
    W^-                   built from ``choose_project_to_give_up``: Lines 12-13 of Algorithm 1.
    (W, X) update         ``calculate_new_payers`` and ``update_solution``: Lines 14-16 of Algorithm 1.

The priority order (the tie-breaking order "p > p'" of the paper) is represented as a list of
projects, from the highest priority to the lowest.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable

from pabutools.election.instance import Instance, Project
from pabutools.election.profile import AbstractApprovalProfile
from pabutools.rules.budgetallocation import BudgetAllocation, AllocationDetails
from pabutools.tiebreaking import TieBreakingRule
from pabutools.utils import Numeric

Payments = dict[int, dict[Project, Numeric]]
"""The load distribution X: payments[i][p] = x_{i,p}."""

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


# =============================================================================================
# Helper functions. Each one corresponds to a definition or to lines of Algorithm 1 in the paper.
#
# All the doctests below use the running example of Section 4 of the paper (unless stated
# otherwise): 3 voters approve all 5 projects, b = 35, so b/n = 35/3, and
#     voters 0, 1 pay 3 each for p1, p2, p3;   voter 2 pays 7 for p4.
# =============================================================================================


def check_equal_shares_solution(
    instance: Instance,
    profile: AbstractApprovalProfile,
    selected: Collection[Project],
    payments: Payments,
) -> None:
    """
    Checks that (W, X) is an equal-shares solution (Section 2 of the paper):

    * Equations (1)-(3): every project in W is fully paid; loads are between 0 and cost(p);
      a voter pays only for selected projects that he approves.
    * Priceable: X_i <= b/n for every voter i.
    * Equal shares: all the voters who pay for the same project pay the same amount.

    (בעברית: בודקת שהפתרון ההתחלתי חוקי, ואם לא - זורקת ValueError.)

    Raises
    ------
        ValueError
            If (W, X) is not an equal-shares solution.

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)

    A valid equal-shares solution - nothing is raised:

    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> check_equal_shares_solution(inst, prof, [p1, p2, p3, p4], X)

    p1 is paid in unequal shares (4 and 2):

    >>> bad = {0: {p1: 4, p2: 3, p3: 3}, 1: {p1: 2, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> check_equal_shares_solution(inst, prof, [p1, p2, p3, p4], bad)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: p1 is not paid in equal shares

    p4 is selected but nobody pays for it:

    >>> check_equal_shares_solution(inst, prof, [p4], {})  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: p4 is not fully paid
    """
    pass  # Empty implementation


def calculate_payers(payments: Payments, project: Project) -> set[int]:
    """
    Computes N_p(X) = {i in N : x_{i,p} > 0}, the voters who currently pay for the project.

    Examples
    --------
    >>> from pabutools.election import Project
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> calculate_payers(X, p1)
    {0, 1}
    >>> calculate_payers(X, p4)
    {2}
    >>> calculate_payers(X, p5)
    set()
    """
    return set()  # Empty implementation


def calculate_remaining_budgets(
    instance: Instance, profile: AbstractApprovalProfile, payments: Payments
) -> dict[int, Numeric]:
    """
    Computes b/n - X_i for every voter i: what remains in the virtual wallet of the voter.

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)
    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> remaining = calculate_remaining_budgets(inst, prof, X)
    >>> {i: str(r) for i, r in sorted(remaining.items())}
    {0: '8/3', 1: '8/3', 2: '14/3'}
    """
    return {}  # Empty implementation


def can_afford(
    voter: int,
    project: Project,
    share: Numeric,
    payments: Payments,
    remaining_budgets: dict[int, Numeric],
    priority: list[Project] | None = None,
) -> bool:
    """
    Checks whether the capacity of the voter is at least ``share`` (= cost(p)/t).

    Without ``priority``: kappa_i(X) >= share, equation (4) of the paper:
    kappa_i(X) = max{z_i - epsilon, b/n - X_i}. Since epsilon is smaller than any gap between
    two distinct loads (Section 3), z_i - epsilon >= share exactly when z_i > share. So the voter can
    afford the share if it remains in his wallet, or if he pays MORE than the share for some
    project (and gives that project up).

    With ``priority`` (the tie-consistent variant, Section 4.1): kappa_{i,p}(X) >= share, where
    kappa_{i,p}(X) = max{kappa_i(X), max{x_{i,p'} : p > p', p' in W}}. That is, the voter may also give
    up a project p' with a load EQUAL to the share, if p' has a lower priority than ``project``.

    (בעברית: האם המצביע יכול לשלם share - מהיתרה בארנק, או ע"י ויתור על פרויקט שהוא משלם עליו יותר.)

    Examples
    --------
    >>> from pabutools.election import Project
    >>> from pabutools.fractions import frac
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> remaining = {0: frac(8, 3), 1: frac(8, 3), 2: frac(14, 3)}

    Voter 0 has only 8/3 left, but he pays 3 > 2 for p1, so he can pay 2:

    >>> can_afford(0, p5, 2, X, remaining)
    True

    Voter 0 cannot pay 10/3: 8/3 < 10/3, and his largest load is 3 < 10/3:

    >>> can_afford(0, p5, frac(10, 3), X, remaining)
    False

    Voter 2 has 14/3 >= 10/3 left in his wallet:

    >>> can_afford(2, p5, frac(10, 3), X, remaining)
    True

    Example 4.1 of the paper, b = 6: voter 1 pays exactly 2 for c and has 1 left. He cannot pay 2 for b,
    unless the tie-consistent variant is used and c has a lower priority than b:

    >>> a, b, c = Project("a", 1), Project("b", 4), Project("c", 2)
    >>> Y = {0: {a: 1}, 1: {c: 2}}
    >>> can_afford(1, b, 2, Y, {0: 2, 1: 1})
    False
    >>> can_afford(1, b, 2, Y, {0: 2, 1: 1}, priority=[a, b, c])
    True
    """
    return False  # Empty implementation


def calculate_t_p(
    project: Project,
    profile: AbstractApprovalProfile,
    payments: Payments,
    remaining_budgets: dict[int, Numeric],
    priority: list[Project] | None = None,
) -> int | None:
    """
    Line 6 of Algorithm 1: computes t_p, the largest integer t > |N_p(X)| such that at least t
    approvers of p can afford cost(p)/t (see :py:func:`can_afford`).

    Returns None if there is no such t (t_p = -infinity in the paper).

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> from pabutools.fractions import frac
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)
    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> remaining = {0: frac(8, 3), 1: frac(8, 3), 2: frac(14, 3)}

    p1 is paid by 2 voters, but all 3 can pay 6/3 = 2:

    >>> calculate_t_p(p1, prof, X, remaining)
    3

    All 3 voters can pay 7/3 for p4:

    >>> calculate_t_p(p4, prof, X, remaining)
    3

    For p5: only voter 2 can pay 10/3, only voter 2 can pay 10/2 = 5 (he pays 7 for p4),
    and nobody can pay 10:

    >>> calculate_t_p(p5, prof, X, remaining) is None
    True
    """
    return None  # Empty implementation


def find_best_project(
    instance: Instance,
    profile: AbstractApprovalProfile,
    payments: Payments,
    remaining_budgets: dict[int, Numeric],
    priority: list[Project],
    tie_consistent: bool = False,
) -> tuple[Project, Numeric] | None:
    """
    Lines 4-9 of Algorithm 1: finds the project p* with the lowest price per voter
    pi* = cost(p)/t_p, among all the projects with t_p != -infinity.
    Ties between projects with the same price are broken by ``priority``.

    Returns None if no project has t_p != -infinity (the flag of Algorithm 1 stays down),
    which means that the solution is stable.

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> from pabutools.fractions import frac
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)
    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> remaining = {0: frac(8, 3), 1: frac(8, 3), 2: frac(14, 3)}

    p1, p2, p3 all have the price 2 (p4 has 7/3); p1 has the highest priority:

    >>> best_project, best_price = find_best_project(inst, prof, X, remaining, [p1, p2, p3, p4, p5])
    >>> best_project.name, str(best_price)
    ('p1', '2')

    A stable solution: a single voter with 5 cannot afford a project of cost 7.

    >>> q = Project("q", 7)
    >>> inst1 = Instance([q], budget_limit=5)
    >>> prof1 = ApprovalProfile([ApprovalBallot([q])], instance=inst1)
    >>> find_best_project(inst1, prof1, {}, {0: 5}, [q]) is None
    True
    """
    return None  # Empty implementation


def calculate_the_set_S(
    project: Project,
    price: Numeric,
    profile: AbstractApprovalProfile,
    payments: Payments,
    remaining_budgets: dict[int, Numeric],
) -> set[int]:
    """
    Line 11 of Algorithm 1: computes the set S of the approvers of p* who do not pay for p* yet,
    and whose remaining budget b/n - X_i is smaller than pi*.
    These voters must give up a project in order to pay for p*.

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> from pabutools.fractions import frac
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)

    In the running example, voter 2 has 14/3 >= 2 left, so nobody has to give up a project for p1:

    >>> X = {0: {p1: 3, p2: 3, p3: 3}, 1: {p1: 3, p2: 3, p3: 3}, 2: {p4: 7}}
    >>> calculate_the_set_S(p1, 2, prof, X, {0: frac(8, 3), 1: frac(8, 3), 2: frac(14, 3)})
    set()

    Later, after p1 and p2 are paid by all three voters, voter 2 has only 2/3 left,
    so he must give up a project to pay 2 for p3:

    >>> X2 = {0: {p1: 2, p2: 2, p3: 3}, 1: {p1: 2, p2: 2, p3: 3}, 2: {p1: 2, p2: 2, p4: 7}}
    >>> calculate_the_set_S(p3, 2, prof, X2, {0: frac(14, 3), 1: frac(14, 3), 2: frac(2, 3)})
    {2}
    """
    return set()  # Empty implementation


def choose_project_to_give_up(voter: int, payments: Payments, priority: list[Project]) -> Project:
    """
    Line 12 of Algorithm 1: chooses the project in W that the voter pays the most for.
    This project is added to W^- (Line 13).
    If there are several such projects, the one with the lowest priority is chosen
    (our choice; the paper allows any of them).

    Examples
    --------
    >>> from pabutools.election import Project
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> X2 = {0: {p1: 2, p2: 2, p3: 3}, 1: {p1: 2, p2: 2, p3: 3}, 2: {p1: 2, p2: 2, p4: 7}}
    >>> choose_project_to_give_up(2, X2, [p1, p2, p3, p4, p5]).name
    'p4'

    Two projects with the same (largest) load: the one with the lower priority is given up.

    >>> choose_project_to_give_up(0, {0: {p1: 3, p2: 3}}, [p1, p2, p3, p4, p5]).name
    'p2'
    """
    return None  # Empty implementation


def calculate_new_payers(
    project: Project,
    price: Numeric,
    profile: AbstractApprovalProfile,
    payments: Payments,
    remaining_budgets: dict[int, Numeric],
    priority: list[Project] | None = None,
) -> set[int]:
    """
    Line 15 of Algorithm 1: computes the approvers of p* whose capacity is at least pi*.
    These are the voters who will pay pi* for p* (by the choice of t_p, there are exactly t_p of them).

    Examples
    --------
    >>> from pabutools.election import Instance, Project, ApprovalProfile, ApprovalBallot
    >>> from pabutools.fractions import frac
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> inst = Instance([p1, p2, p3, p4, p5], budget_limit=35)
    >>> prof = ApprovalProfile([ApprovalBallot([p1, p2, p3, p4, p5]) for _ in range(3)], instance=inst)
    >>> X2 = {0: {p1: 2, p2: 2, p3: 3}, 1: {p1: 2, p2: 2, p3: 3}, 2: {p1: 2, p2: 2, p4: 7}}
    >>> remaining = {0: frac(14, 3), 1: frac(14, 3), 2: frac(2, 3)}
    >>> sorted(calculate_new_payers(p3, 2, prof, X2, remaining))
    [0, 1, 2]
    """
    return set()  # Empty implementation


def update_solution(
    selected: set[Project],
    payments: Payments,
    project: Project,
    price: Numeric,
    new_payers: set[int],
    removed_projects: set[Project],
) -> None:
    """
    Lines 14-16 of Algorithm 1: updates (W, X) in place:

    * W := (W U {p*}) minus W^-                                  (Line 14)
    * x_{i,p*} := pi* for every new payer i                       (Line 15)
    * x_{i,p} := 0 for every voter i and every p in W^-           (Line 16)

    Zero loads are deleted from ``payments``.

    Examples
    --------
    >>> from pabutools.election import Project
    >>> p1, p2, p3, p4, p5 = [Project(f"p{k}", c) for k, c in zip(range(1, 6), [6, 6, 6, 7, 10])]
    >>> W = {p1, p2, p3, p4}
    >>> X2 = {0: {p1: 2, p2: 2, p3: 3}, 1: {p1: 2, p2: 2, p3: 3}, 2: {p1: 2, p2: 2, p4: 7}}

    Voter 2 gives up p4, and p3 is paid 2 by all three voters:

    >>> update_solution(W, X2, p3, 2, {0, 1, 2}, {p4})
    >>> sorted(p.name for p in W)
    ['p1', 'p2', 'p3']
    >>> {i: {p.name: str(v) for p, v in sorted(X2[i].items())} for i in sorted(X2)}
    {0: {'p1': '2', 'p2': '2', 'p3': '2'}, 1: {'p1': '2', 'p2': '2', 'p3': '2'}, 2: {'p1': '2', 'p2': '2', 'p3': '2'}}
    """
    pass  # Empty implementation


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

    Outline of the implementation (Algorithm 1 of the paper, with the helper functions of this module):

    0. Check the initial solution (:py:func:`check_equal_shares_solution`) and compute the
       priority order from ``tie_breaking``.
    1. Repeat until the solution is stable (Line 1):
       a. Compute b/n - X_i for every voter (:py:func:`calculate_remaining_budgets`; Line 2).
       b. Find p* and pi* (:py:func:`find_best_project`, which uses :py:func:`calculate_t_p` and
          :py:func:`can_afford`; Lines 3-9). If there is none, the solution is stable: stop (Line 17).
       c. Compute S (:py:func:`calculate_the_set_S`; Line 11), and W^- by choosing for every voter
          in S the project he gives up (:py:func:`choose_project_to_give_up`; Lines 12-13).
       d. Compute the new payers of p* (:py:func:`calculate_new_payers`) and update (W, X)
          (:py:func:`update_solution`; Lines 14-16).
    2. Return W as a BudgetAllocation, with X in an :py:class:`AMESAllocationDetails`.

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
