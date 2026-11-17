__all__ = ['NullSpace']


class NullSpace:
    """
    The null space of the linear operator of a `petscsolve`.

    Passed to `petscsolve` as `nullspace` and/or `transpose_nullspace`, it is
    attached to the generated Jacobian with `MatSetNullSpace` and/or
    `MatSetTransposeNullSpace`. PETSc then removes the null space from the
    Krylov search directions (`nullspace`), so that it returns the solution
    with no part along the null space (zero mean for the constant null
    space), and the null space of the transpose from the right hand side
    (`transpose_nullspace`), so that the system solved has a solution
    (is consistent). See
    https://petsc.org/main/manual/ksp/#solving-singular-systems

    Parameters
    ----------
    constant : bool
        Whether the null space is spanned by the constant vector, as for the
        Laplacian with Neumann conditions on the whole boundary. Only the
        constant null space is currently supported.

    Examples
    --------
    >>> NullSpace(constant=True)
    NullSpace(constant=True)
    """

    def __init__(self, constant=False):
        if not constant:
            raise NotImplementedError(
                "Only the constant null space is currently supported, "
                "use `NullSpace(constant=True)`."
            )
        self._constant = bool(constant)

    @property
    def constant(self):
        return self._constant

    def __eq__(self, other):
        return isinstance(other, NullSpace) and self.constant == other.constant

    def __hash__(self):
        return hash((type(self).__name__, self.constant))

    def __repr__(self):
        return f"NullSpace(constant={self.constant})"
