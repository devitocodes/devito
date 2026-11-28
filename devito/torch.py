"""PyTorch autograd for explicit spatial Devito stencils."""

import operator
from functools import reduce

import sympy
import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule

from devito import Eq, Function, configuration
from devito.finite_differences.differentiable import diff2sympy
from devito.symbolics import indexify, retrieve_indexed
from devito.tools import dtype_to_torch

__all__ = ['TorchStencil']


_TORCH_FUNCTIONS = {
    sympy.Abs: torch.abs,
    sympy.cos: torch.cos,
    sympy.exp: torch.exp,
    sympy.log: torch.log,
    sympy.sin: torch.sin,
    sympy.tan: torch.tan,
    sympy.tanh: torch.tanh,
}


def _lower_expression(expr, graph, nodes):
    """Translate scalar stencil arithmetic to elementwise tensor operations."""
    if expr in nodes:
        return nodes[expr]
    if expr.is_number and expr.is_real:
        return int(expr) if expr.is_Integer else float(expr)

    if isinstance(expr, sympy.Add):
        operation = operator.add
    elif isinstance(expr, sympy.Mul):
        operation = operator.mul
    elif isinstance(expr, sympy.Pow):
        operation = operator.pow
    else:
        operation = _TORCH_FUNCTIONS.get(expr.func)
        if operation is None:
            raise ValueError(f'Unsupported stencil expression: {expr}')
        args = tuple(_lower_expression(arg, graph, nodes) for arg in expr.args)
        return graph.call_function(operation, args)

    args = (_lower_expression(arg, graph, nodes) for arg in expr.args)
    return reduce(lambda a, b: graph.call_function(operation, (a, b)), args)


class TorchStencil(torch.nn.Module):
    """Evaluate a Devito spatial stencil with native PyTorch autograd.

    Pass an expression and its input Functions in tensor argument order. The
    Functions must be unstaggered, live on the same grid, and share a float32
    or float64 dtype. Each CPU tensor supplies the corresponding Function's
    domain values. Ghost cells are fixed at zero.
    """

    def __init__(self, expression, *inputs):
        super().__init__()
        if not inputs or any(not isinstance(f, Function) or f.is_TimeFunction
                             for f in inputs):
            raise TypeError('Expected spatial Devito Functions')
        if len({f.name for f in inputs}) != len(inputs):
            raise ValueError('Input Functions must have distinct names')
        first = inputs[0]
        grid = first.grid
        if grid is None or any(f.grid is not grid or f.dimensions != grid.dimensions
                               or f.shape != grid.shape or not f.staggered.on_node
                               or f.dtype != first.dtype for f in inputs):
            raise ValueError('Expected unstaggered Functions of one dtype on one grid')
        if first.dtype.__name__ not in ('float32', 'float64'):
            raise TypeError('Expected float32 or float64 Functions')
        if configuration['mpi']:
            raise NotImplementedError('TorchStencil requires serial grid storage')

        self._shape = tuple(grid.shape)
        self._dtype = dtype_to_torch(first.dtype)
        self._input_count = len(inputs)

        name = '_torch_stencil'
        while any(f.name == name for f in inputs):
            name += '_'
        output = Function(name=name, grid=grid, space_order=0, dtype=first.dtype)
        rhs = diff2sympy(indexify(Eq(output, expression).evaluate.rhs))
        accesses = tuple(dict.fromkeys(retrieve_indexed(rhs)))
        if {a.function for a in accesses} != set(inputs):
            raise ValueError('Supply each Function read by the stencil as an input')

        accesses = sorted(accesses, key=lambda a: inputs.index(a.function))
        graph = Graph()
        nodes = {}
        offsets = [[] for _ in inputs]
        for i, access in enumerate(accesses):
            offset = tuple(
                j - d for j, d in zip(access.indices, grid.dimensions, strict=True)
            )
            if any(not j.is_Integer for j in offset):
                raise ValueError('Stencil reads must use fixed integer offsets')
            offset = tuple(int(j) for j in offset)
            if any(not -left <= j <= right for j, (left, right) in
                   zip(offset, access.function._size_halo, strict=True)):
                raise ValueError('Stencil offsets exceed the input Function halo')
            offsets[inputs.index(access.function)].append(offset)
            nodes[access] = graph.placeholder(f'read_{i}')

        self._padding = []
        self._slices = []
        for field_offsets in offsets:
            halo = tuple((max(0, -min(axis)), max(0, max(axis)))
                         for axis in zip(*field_offsets, strict=True))
            self._padding.append(tuple(n for pair in reversed(halo) for n in pair))
            self._slices.append(tuple(
                tuple(slice(left+j, left+j+n) for (left, _), j, n in
                      zip(halo, offset, self._shape, strict=True))
                for offset in field_offsets
            ))

        scalar = rhs.xreplace(grid.spacing_map)
        self._coordinates = []
        for axis, dim in enumerate(grid.dimensions):
            if dim in scalar.free_symbols:
                nodes[dim] = graph.placeholder(f'coordinate_{axis}')
                self._coordinates.append(axis)
        graph.output(_lower_expression(scalar, graph, nodes))
        self._evaluate = GraphModule({}, graph)

    def forward(self, *inputs):
        if len(inputs) != self._input_count:
            raise ValueError('Pass one tensor for each stencil input Function')
        for tensor in inputs:
            if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu'
                    or tensor.dtype != self._dtype or tensor.shape != self._shape
                    or tensor.layout != torch.strided):
                raise ValueError('Expected CPU tensors matching the grid and dtype')

        reads = []
        for value, padding, slices in zip(inputs, self._padding, self._slices,
                                          strict=True):
            padded = F.pad(value, padding) if any(padding) else value
            reads.extend(padded[index] for index in slices)

        for axis in self._coordinates:
            size = self._shape[axis]
            shape = [1] * len(self._shape)
            shape[axis] = size
            reads.append(torch.arange(size, dtype=self._dtype,
                                      device=inputs[0].device).reshape(shape))
        return self._evaluate(*reads)
