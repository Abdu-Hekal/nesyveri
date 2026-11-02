import itertools
import warnings

import nnf


def resolve_num_sequences(args, config: dict, default: int = 500) -> int:
    """
    Resolve num_sequences from CLI (args) or config.
    Prefer CLI when explicitly provided (args.num_sequences is not None).
    """
    args_val = getattr(args, "num_sequences", None)
    config_val = config.get("num_sequences", default)
    return int(args_val if args_val is not None else config_val)


def cap_num_sequences(requested: int, available: int, source_name: str = "dataset") -> int:
    """
    Cap requested count to available; warn if capping.
    Use when loading from a fixed-size dataset and requested > available.

    Returns:
        min(requested, available)
    """
    if requested <= available:
        return requested
    warnings.warn(
        f"Requested {requested} sequences but only {available} available in {source_name}. "
        f"Using {available}.",
        UserWarning,
        stacklevel=2,
    )
    return available


def get_constraint_from_group(group: set[nnf.Var]) -> nnf.NNF:
    return nnf.Or(group) & nnf.And(
        {~var1 | ~var2 for var1, var2 in itertools.combinations(group, r=2)}
    )
