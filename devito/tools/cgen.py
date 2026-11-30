"""Utilities for building C struct declarations with cgen."""

import cgen as c


def make_struct(name, fields):
    """Build a struct from cgen declarations or pairs of C types and field names."""
    members = []
    for field in fields:
        if not isinstance(field, c.Generable):
            dtype, fieldname = field
            field = c.Value(str(dtype), fieldname)
        members.append(field)
    return c.Struct(name, members)
