"""Per-device budget checks for caller-supplied model replays."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Outcome:
    """Additional charge, including terminal residue, and model feasibility."""
    additional: tuple
    feasible: bool


@dataclass(frozen=True)
class Decision:
    actions: tuple
    accepted: bool
    reserve: tuple


def _charges(values):
    try:
        charges = tuple(Fraction(value) for value in values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Charges must be finite numbers") from error
    if not charges or any(value < 0 for value in charges):
        raise ValueError("Expected nonempty, nonnegative per-device charges")
    return charges


def select(backup, proposal, *, state, settled, budgets, outcomes, replay):
    """Check complete suffixes against every declared outcome.

    replay(state, actions, outcome) returns Outcome without mutating state.
    The caller supplies the full outcome set, carries rainflow memory in state,
    and supplies conservative bounds on future charge and remaining constraints.
    """
    outcomes = tuple(outcomes)
    if not outcomes:
        raise ValueError("At least one outcome is required")
    settled, budgets = _charges(settled), _charges(budgets)
    if len(settled) != len(budgets):
        raise ValueError("Settled charge and budgets have different device counts")

    def certify(actions):
        bounds = []
        for branch in outcomes:
            result = replay(state, actions, branch)
            future = _charges(result.additional)
            if len(future) != len(budgets):
                raise ValueError("Replay returned a different device count")
            if not result.feasible:
                return None
            bounds.append(future)
        reserve = tuple(max(values) for values in zip(*bounds))
        if any(c + v > b for c, v, b in zip(settled, reserve, budgets)):
            return None
        return reserve

    backup = tuple(backup)
    reserve = certify(backup)
    if reserve is None:
        raise ValueError("Current state has no certified retained suffix")
    if proposal is not None:
        proposal = tuple(proposal)
        if len(proposal) == len(backup):
            proposed_reserve = certify(proposal)
            if proposed_reserve is not None:
                return Decision(proposal, True, proposed_reserve)
    return Decision(backup, False, reserve)

