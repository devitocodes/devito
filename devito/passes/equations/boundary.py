from devito.operations.boundary import Boundary
from devito.tools import as_tuple

__all__ = ['lower_boundary']


def lower_boundary(expressions):
    """
    Replace the Boundaries among `expressions` with the equations they define.

    Each Boundary is matched with the equations updating its field. Right
    after each of them come, slab by slab, the equations the Boundaries
    define there. Boundaries reaching the same slab compose in the order they
    were given: the first receives the update as written, each next one the
    equations of its field the previous ones defined on the slab, which it
    replaces with its own; the other equations, such as those a Boundary
    defines elsewhere, are kept. Each Boundary first applies its
    `subs` to the equations it receives. An equation object defined more
    than once, such as one a Boundary shares between the updates reading it,
    is written once, where first defined. The expressions are still
    unevaluated, so a Boundary sees the derivatives as the user wrote them.

    Parameters
    ----------
    expressions : Eq or Boundary or list of them
        The input of an Operator.

    Raises
    ------
    ValueError
        If no equation updates the field of a Boundary, or if one updating it
        is not defined on ``grid.physical``.
    """
    expressions = as_tuple(expressions)
    boundaries = [i for i in expressions if isinstance(i, Boundary)]
    if not boundaries:
        return expressions
    eqs = [i for i in expressions if not isinstance(i, Boundary)]

    matches = {}
    for b in boundaries:
        matched = [e for e in eqs if _writes(e) & b.components]
        if not matched:
            raise ValueError(f"{b}: no equation updates `{b.field.name}`")
        for e in matched:
            if e.subdomain is not b.grid.physical:
                raise ValueError(f"{b}: `{e}` updates `{b.field.name}` outside "
                                 "of `grid.physical`; define it with "
                                 "`subdomain=grid.physical`")
        matches[b] = matched

    processed = []
    written = set()
    for e in eqs:
        processed.append(e)
        applied = [b for b in boundaries if any(e is i for i in matches[b])]
        if not applied:
            continue
        for region in applied[0].grid.boundary:
            defined = None
            for b in applied:
                if not any(region is r for r in b.regions):
                    continue
                if defined is None:
                    defined = list(as_tuple(b.defines(b.substitute(e), region)))
                else:
                    defined = [j for i in defined
                               for j in (as_tuple(b.defines(b.substitute(i), region))
                                         if _writes(i) & b.components
                                         and i.subdomain is region else (i,))]
            for i in defined or ():
                if id(i) not in written:
                    written.add(id(i))
                    processed.append(i)

    return tuple(processed)


def _writes(expr):
    """The Functions an expression writes to."""
    try:
        lhs = expr.lhs
    except AttributeError:
        return frozenset()
    if lhs.is_Matrix:
        return frozenset(i.function for i in lhs.values())
    try:
        return frozenset({lhs.function})
    except AttributeError:
        return frozenset()
