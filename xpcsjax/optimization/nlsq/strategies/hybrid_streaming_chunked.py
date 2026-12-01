"""Chunked value, gradient and Hessian for the layer-2 streaming branch (#98).

The data term of a loss is a sum over rows, so its value, gradient and Hessian
are sums over chunks of rows. Only one chunk is ever differentiated at a time,
which bounds the memory of the three. An optional penalty depends on the loss
itself (``R(params, S)``); it is applied once, on the accumulated sum.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


class ChunkedObjective:
    """A loss ``S(params) + R(params, S)`` evaluated in chunks of rows.

    Parameters
    ----------
    data_term : callable
        ``data_term(params, rows, aux)`` returns the sum over ``rows`` of the
        data loss. ``rows`` is a tuple of arrays (or ``None``) cut to one chunk;
        ``aux`` is passed through unchanged.
    rows : tuple of numpy.ndarray or None
        The whole data, one entry per input of ``data_term``. All arrays that
        are not ``None`` share their first axis, the row axis.
    chunk_size : int
        Rows per chunk.
    penalty : callable, optional
        ``penalty(params, S)``, the extra term given the accumulated data
        term ``S``. Applied once to the accumulated loss, never per chunk;
        ``value_and_grad`` differentiates it once, ``hessian`` twice.

    Attributes
    ----------
    n_rows : int
        Number of rows, ``len(rows[0])``.
    """

    def __init__(
        self,
        data_term: Callable[[jax.Array, tuple[Any, ...], Any], jax.Array],
        rows: tuple[np.ndarray | None, ...],
        *,
        chunk_size: int,
        penalty: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    ) -> None:
        self._rows = rows
        self._chunk_size = int(chunk_size)
        if self._chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
        self._penalty = penalty
        if rows[0] is None:
            raise ValueError("rows[0] sets the number of rows and cannot be None")
        self.n_rows = len(rows[0])

        def value_and_grad(params, chunk, aux):
            return jax.value_and_grad(lambda q: data_term(q, chunk, aux))(params)

        def hessian(params, chunk, aux):
            return jax.hessian(lambda q: data_term(q, chunk, aux))(params)

        self._chunk_value_and_grad = jax.jit(value_and_grad)
        self._chunk_hessian = jax.jit(hessian)

    def _chunks(self):
        for start in range(0, self.n_rows, self._chunk_size):
            rows = slice(start, start + self._chunk_size)
            yield jax.tree.map(lambda a, rows=rows: a[rows], self._rows)

    def _total_loss(self, n):
        """``F(z) = S + R(params, S)`` for ``z = (params, S)``, ``n`` parameters."""
        penalty = self._penalty

        def total_loss(z):
            return z[n] + penalty(z[:n], z[n])

        return total_loss

    def _penalized_first(self, params, total):
        """Return ``F`` and its gradient in ``z = (params, S)``."""
        return jax.value_and_grad(self._total_loss(params.shape[0]))(jnp.append(params, total))

    def _penalized_second(self, params, total):
        """Return the gradient and the Hessian of ``F`` in ``z = (params, S)``."""
        total_loss = self._total_loss(params.shape[0])
        z = jnp.append(params, total)
        return jax.grad(total_loss)(z), jax.hessian(total_loss)(z)

    # jaxopt's line search calls the loss with compilation disabled, and every
    # chunk would then run op by op (measured: 8.4 s per evaluation on 900,180
    # rows at the default chunk size, 0.2 s compiled).
    @jax.disable_jit(False)
    def value_and_grad(self, params: Any, aux: Any = None) -> tuple[jax.Array, jax.Array]:
        """Value and gradient of the loss at ``params``."""
        params = jnp.asarray(params)
        total = jnp.zeros(())
        grad = jnp.zeros_like(params)
        for chunk in self._chunks():
            # wait for each chunk so that no more than one is in flight
            value, chunk_grad = jax.block_until_ready(
                self._chunk_value_and_grad(params, chunk, aux)
            )
            total = total + value
            grad = grad + chunk_grad
        if self._penalty is None:
            return total, grad
        value, dz = self._penalized_first(params, total)
        n = params.shape[0]
        return value, dz[:n] + dz[n] * grad

    @jax.disable_jit(False)
    def hessian(self, params: Any, aux: Any = None) -> np.ndarray:
        """Hessian of the loss at ``params``."""
        params = jnp.asarray(params)
        n = params.shape[0]
        total = jnp.zeros(())
        grad = jnp.zeros_like(params)
        hess = jnp.zeros((n, n), dtype=params.dtype)
        for chunk in self._chunks():
            hess = hess + jax.block_until_ready(self._chunk_hessian(params, chunk, aux))
            if self._penalty is not None:
                value, chunk_grad = jax.block_until_ready(
                    self._chunk_value_and_grad(params, chunk, aux)
                )
                total = total + value
                grad = grad + chunk_grad
        if self._penalty is None:
            return np.asarray(hess)
        dz, ddz = self._penalized_second(params, total)
        # chain rule through S: F(params, S(params))
        jac = jnp.vstack([jnp.eye(n, dtype=params.dtype), grad[None, :]])
        return np.asarray(jac.T @ ddz @ jac + dz[n] * hess)
