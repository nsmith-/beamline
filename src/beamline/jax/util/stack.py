"""Helpers for batches of identically-structured modules"""

import equinox as eqx
import jax
import jax.numpy as jnp


def broadcast_scalar_leaves[T](tree: T) -> T:
    """Give every numeric leaf of a batched module the leading batch axis

    ``eqx.filter_vmap`` over a function constructing a module batches its array
    outputs, but passes Python scalars (e.g. a radius that does not depend on the
    batch index) through unchanged. That mix is fragile: anything promoting the
    scalars to arrays (such as ``jax.lax.stop_gradient``) produces rank-0 leaves
    that can no longer be mapped over.
    """
    arrays = jax.tree.leaves(eqx.filter(tree, eqx.is_array))
    if not arrays:
        msg = "A batched module must have at least one array leaf"
        raise ValueError(msg)
    n = arrays[0].shape[0]
    return jax.tree.map(
        lambda x: (
            jnp.broadcast_to(x, (n, *jnp.shape(x)))
            if eqx.is_array_like(x) and not eqx.is_array(x)
            else x
        ),
        tree,
    )
