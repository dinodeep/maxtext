# Copyright 2026
"""S1 (`te_dense_prequantize_once`): quantize the scanned decoder layers' TE dense weights once per step.

With `quantization=te_fp8_currentscaling`, TE's dense quantizes each weight's local shard at every use (amax of the
shard, all-reduce, scale, cast, FP8 all-gather): 2 passes (fwd + remat/bwd) x microbatches, plus a duplicate chain
made by XLA's collective pipeliner. Here the local shards of every TE current-scaling `DenseGeneral` kernel in the
scanned layer stacks (MLA projections in all layers, MLP in the dense layers) are quantized once per step, before the
gradient-accumulation loop: per-layer amax over the whole stacked weight (XLA: a local reduce and one all-reduce over
the axes that shard it, combined across weights), scale, cast -> FP8 shards [L, ...] + scale_inv [L]. They reach the
layers as extra scan inputs; `DenseGeneral` hands the layer's slice to TE dense (`prequantized_kernel=`), which skips
its kernel quantizer. The FP8 per-layer all-gather stays as it is and the weight gradient goes to the BF16 kernel.

Plumbing (trace-time Python context, nothing stored in the model): `step_scope` (GA loop) -> `stack_prequant` (layer
scan xs) -> `layer_scope` (per scanned layer: module id -> slices) -> `call_scope` (DenseGeneral -> te_dot_general).
"""

import contextlib
import os
import re
import contextvars

import jax
from flax import nnx

from maxtext.utils import max_logging

_STEP = contextvars.ContextVar("te_prequant_step", default=None)  # {stack: {key: (data[L, ...], scale_inv[L])}}
_LAYER = contextvars.ContextVar("te_prequant_layer", default=None)  # {id(DenseGeneral): {slice_key: (data, sinv)}}
_CALL = contextvars.ContextVar("te_prequant_call", default=None)  # (data, scale_inv) of the current dot
_PREGATHER_MESH = contextvars.ContextVar("te_prequant_pregather_mesh", default=None)  # S2/M1: mesh, stacks replicated
# S2 peel: {stack: gathered tree} filled by the layer scans of the peeled microbatch, or None (not emitting).
_EMIT = contextvars.ContextVar("te_prequant_emit", default=None)
# Local dense grads (`te_dense_local_grad_accum`): {"cfg": LocalGradConfig, "sinks": {stack: {key: [L, D, ...]}}}.
_LG = contextvars.ContextVar("te_prequant_local_grad", default=None)
# Mesh axes that shard the activation batch (the wgrad GEMMs' contraction): the local partials are per device over them.
LOCAL_GRAD_BATCH_AXES = ("data", "fsdp", "fsdp_transpose", "expert")

STACKS = ("dense_layers", "moe_layers")
_SEP = "|"


# mla_fused_down_proj: slice key of the fused [wq_a | wkv_a] stack, registered under wq_a's module.
FUSED_DOWN = "fused_down"


def _slice_key(slice_bounds):
  if isinstance(slice_bounds, str):
    return slice_bounds
  return "full" if slice_bounds is None else f"{int(slice_bounds[0])}:{int(slice_bounds[1])}"


def fused_down_active(config):
  """mla_fused_down_proj: wq_a and wkv_a run as one GEMM (S1 pre-quantizes their concatenation as one stack)."""
  return bool(getattr(config, "mla_fused_down_proj", False)) and getattr(config, "q_lora_rank", 0) > 0


def _is_te_current_scaling_dense(node):
  from maxtext.layers import linears, quantizations  # pylint: disable=import-outside-toplevel
  from transformer_engine.common import recipe  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

  from maxtext.layers import moe  # pylint: disable=import-outside-toplevel

  if not isinstance(node, (linears.DenseGeneral, moe.GateLogit)):
    return False
  quant = getattr(node, "quant", None)
  if not isinstance(quant, quantizations.TransformerEngineQuantization):
    return False
  return isinstance(getattr(quant, "_recipe", None), recipe.Float8CurrentScaling)


def _router_selected(config):
  """S2 (`te_dense_pregather_once` with `te_dense_pregather_scope='all'`): the MoE layers' router joins the set."""
  return getattr(config, "te_dense_pregather_once", False) and getattr(config, "te_dense_pregather_scope", "") == "all"


def _selected(path, config=None):
  """MLA projections in every scanned layer, the MLP only in the dense layers (the MoE layers' shared expert runs
  inside TE's MoE block, MXFP8). With S2 (scope 'all') also the MoE layers' router (GateLogit `.../gate`)."""
  names = [str(p) for p in path]
  if "self_attention" in names:
    return True
  if names[1] == "moe_layers" and names[-1] == "gate":
    return config is not None and _router_selected(config)
  return names[1] == "dense_layers" and "mlp" in names


def _slices_for(path, config):
  last = str(path[-1])
  nope = getattr(config, "qk_nope_head_dim", 0)
  if last == "wkv_b" and getattr(config, "mla_sliced_wkv_b_fp8", False):
    return [(0, nope), (nope, nope + config.v_head_dim)]
  if last == "wq_b" and getattr(config, "mla_sliced_wq_b_fp8", False):
    return [(0, nope), (nope, nope + config.qk_rope_head_dim)]
  return [None]


def _array(v):
  if hasattr(v, "get_value"):
    return v.get_value()
  return getattr(v, "value", v)


def _get(state, path):
  v = state
  for k in path:
    v = v[k]
  return _array(v)


def compute_step_prequant(model, params, config):
  """Pre-quantizes the selected kernels of `model`'s scanned stacks from `params` (the GA loop's params).

  Returns {stack_name: {"<rel/path>|<slice>": (fp8 data [L, ...], f32 scale_inv [L])}}.
  """
  from transformer_engine.jax.dense import prequantize_kernel_stack  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

  out = {}
  names = []
  for path, node in nnx.iter_graph(model):
    if len(path) < 3 or str(path[0]) != "decoder" or str(path[1]) not in STACKS:
      continue
    if not _is_te_current_scaling_dense(node) or not _selected(path, config):
      continue
    kernel = _get(params, tuple(path) + ("kernel",))
    rel = "/".join(str(p) for p in path[2:])
    slices = _slices_for(path, config)
    if fused_down_active(config) and "self_attention" in [str(p) for p in path] and str(path[-1]) in ("wq_a", "wkv_a"):
      if str(path[-1]) == "wkv_a":
        continue  # quantized together with wq_a below
      # mla_fused_down_proj: one stack of the concatenated kernel [.., emb, q_lora + kv_lora + rope], one per-layer
      # scale over both weights (TE's GEMM takes one per-tensor scale per operand).
      kv_kernel = _get(params, tuple(path[:-1]) + ("wkv_a", "kernel"))
      kernel = jax.numpy.concatenate([kernel, kv_kernel.astype(kernel.dtype)], axis=-1)
      slices = [FUSED_DOWN]
    for sb in slices:
      _dbg = os.environ.get("TE_PREQUANT_DEBUG_ONLY")  # debug bisection: regex on "<stack>/<rel>[<slice>]"
      if _dbg and not re.search(_dbg, f"{path[1]}/{rel}[{_slice_key(sb)}]"):
        continue
      data, sinv = prequantize_kernel_stack(
          kernel, layer_axis=config.param_scan_axis, slice_bounds=None if isinstance(sb, str) else sb
      )
      out.setdefault(str(path[1]), {})[rel + _SEP + _slice_key(sb)] = (data, sinv)
      names.append(f"{path[1]}/{rel}[{_slice_key(sb)}] {tuple(kernel.shape)}")
  max_logging.log(f"te_dense_prequantize_once: {len(names)} pre-quantized weight stacks: {names}")
  return out


def pregather(prequant, mesh):
  """S2/M1 (`te_dense_pregather_once`): all-gather the step's FP8 stacks (and their scale_inv) once, before the GA
  loop: a sharding constraint replicated over every mesh axis on each [L, ...] stack. XLA emits one all-gather per
  stack at the top level of the step (outside the GA and layer loops; it may combine them), and the gathered stacks
  stay live through every forward/backward pass of every microbatch. The layers re-pin their slices replicated
  (`layer_registry`), so TE's GEMM custom partitioning sees a replicated RHS and does not all-gather it again."""
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  n = sum(len(v) for v in prequant.values())
  nbytes = sum(int(d.size) * d.dtype.itemsize for v in prequant.values() for d, _ in v.values())
  max_logging.log(f"te_dense_pregather_once: gathering {n} FP8 stacks once per step, {nbytes / 2**30:.3f} GiB per device")
  return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, replicated), prequant)


@contextlib.contextmanager
def step_scope(prequant, replicated_mesh=None, emit=False):
  """`replicated_mesh` (S2/M1): the stacks were pre-gathered; the layers keep their slices replicated on this mesh.

  `emit=True` (S2 peel, `te_dense_pregather_mode=peel`): `prequant` holds the *sharded* S1 stacks; each layer scan
  gathers its layer's slices per layer, outside the layer's remat (so the backward reuses the gathered slice as a
  scan residual instead of re-gathering), and emits the gathered slices as stacked scan outputs, collected by
  `emitted()`."""
  token = _STEP.set(prequant)
  token_m = _PREGATHER_MESH.set(replicated_mesh)
  token_e = _EMIT.set({} if emit else None)
  try:
    yield
  finally:
    _EMIT.reset(token_e)
    _PREGATHER_MESH.reset(token_m)
    _STEP.reset(token)


def emit_mode():
  """True inside a peeled-microbatch scope (S2 peel): the layer scans gather per layer and emit the gathered stacks."""
  return _EMIT.get() is not None


def gather_layer(tree):
  """S2 peel: all-gathers one layer's FP8 slices (replicated on the pre-gather mesh). Called in the layer-scan body
  outside the layer's remat, so XLA pipelines it one layer ahead like the per-layer gather without S2."""
  mesh = _PREGATHER_MESH.get()
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, replicated), tree)


def record_emitted(decoder, layers, gathered_stack):
  """S2 peel: stores a layer scan's emitted [L, ...] gathered stacks under its stack name."""
  out = _EMIT.get()
  for name in STACKS:
    if getattr(decoder, name, None) is layers:
      if name in out:
        raise ValueError(f"te_dense_pregather_mode=peel: stack {name} scanned twice in one microbatch")
      out[name] = gathered_stack
      return
  raise ValueError("te_dense_pregather_mode=peel: emitted stack not found on the decoder")


def emitted():
  """S2 peel: {stack: gathered [L, ...] tree} emitted so far in this peeled-microbatch scope."""
  return dict(_EMIT.get() or {})


def pregather_mesh():
  """The mesh the step's stacks were pre-gathered (replicated) on, or None (S1 only / inactive)."""
  return _PREGATHER_MESH.get()


def replicate(tree):
  """Pins `tree` replicated on the pre-gather mesh (no-op without S2/M1)."""
  mesh = _PREGATHER_MESH.get()
  if mesh is None:
    return tree
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return jax.tree.map(lambda a: jax.lax.with_sharding_constraint(a, replicated), tree)


def stack_prequant(decoder, layers):
  """The step's pre-quantized stacks for `layers` (an attribute of `decoder`), or None."""
  step = _STEP.get()
  if not step:
    return None
  for name in STACKS:
    if getattr(decoder, name, None) is layers and name in step:
      return step[name]
  return None


def layer_registry(layer, layer_prequant, layer_sinks=None):
  """Maps the merged layer's DenseGeneral modules to their slice of `layer_prequant` ((data, scale_inv), plus the
  local-grad sink slice as a third element when `layer_sinks` is given)."""
  reg = {}
  by_rel = {}
  for key, val in layer_prequant.items():
    rel, sk = key.split(_SEP)
    # S2/M1: keep the pre-gathered slice replicated inside the layer (no-op otherwise).
    val = tuple(replicate(val))
    if layer_sinks is not None:
      val = val + (layer_sinks[key],)
    by_rel.setdefault(rel, {})[sk] = val
  for path, node in nnx.iter_graph(layer):
    rel = "/".join(str(p) for p in path)
    if rel in by_rel:
      reg[id(node)] = by_rel.pop(rel)
  if by_rel:
    raise ValueError(f"te_dense_prequantize_once: modules not found in the scanned layer: {sorted(by_rel)}")
  return reg


@contextlib.contextmanager
def layer_scope(registry):
  token = _LAYER.set(registry)
  try:
    yield
  finally:
    _LAYER.reset(token)


def lookup(module, slice_bounds=None):
  reg = _LAYER.get()
  if not reg:
    return None
  entry = reg.get(id(module))
  if entry is None:
    return None
  return entry.get(_slice_key(slice_bounds))


@contextlib.contextmanager
def call_scope(prequant):
  if prequant is None:
    yield
    return
  token = _CALL.set(prequant)
  try:
    yield
  finally:
    _CALL.reset(token)


def current_call():
  """(data, scale_inv) of the current dot's pre-quantized kernel, or None."""
  c = _CALL.get()
  return None if c is None else tuple(c[:2])


def current_sink():
  """Local dense grads: (sink, LocalGradConfig) for the current dot, or None."""
  c = _CALL.get()
  lg = _LG.get()
  if c is None or len(c) < 3 or lg is None:
    return None
  return (c[2], lg["cfg"])


def local_grad_axes(mesh):
  return tuple(a for a in LOCAL_GRAD_BATCH_AXES if a in mesh.shape)


def make_sinks(prequant, mesh, dtype):
  """Zero local-grad accumulators for the S1 stacks: {stack: {key: [L, D, *kernel]}}, dim 1 sharded over the batch
  axes (D = their size), i.e. one full-size per-device partial-sum slot per device."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel

  axes = local_grad_axes(mesh)
  d = 1
  for a in axes:
    d *= mesh.shape[a]
  sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, axes))
  out = jax.tree.map(
      lambda pq: jax.lax.with_sharding_constraint(jnp.zeros((pq[0].shape[0], d) + tuple(pq[0].shape[1:]), dtype), sh),
      prequant,
      is_leaf=lambda v: isinstance(v, tuple),
  )
  nbytes = sum(int(v.size) * v.dtype.itemsize for v in jax.tree.leaves(out)) // d
  max_logging.log(
      f"te_dense_local_grad_accum: local accumulators over {axes} (D={d}), {nbytes / 2**30:.3f} GiB per device"
  )
  return out


@contextlib.contextmanager
def local_grad_scope(mode, mesh, sinks):
  """Local dense grads: inside, the S1 dense calls run TE dense with local_grad=(sink slice, cfg(mode))."""
  from transformer_engine.jax.dense import LocalGradConfig  # pylint: disable=import-outside-toplevel # pytype: disable=import-error

  token = _LG.set({"cfg": LocalGradConfig(mode, mesh, local_grad_axes(mesh)), "sinks": sinks})
  try:
    yield
  finally:
    _LG.reset(token)


def stack_sinks(decoder, layers):
  """Local dense grads: the sinks for `layers` (an attribute of `decoder`), or None."""
  lg = _LG.get()
  if not lg:
    return None
  for name in STACKS:
    if getattr(decoder, name, None) is layers and name in lg["sinks"]:
      return lg["sinks"][name]
  return None


def stop_gradient(tree):
  return jax.lax.stop_gradient(tree)
