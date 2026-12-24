# Copyright 2025-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Functions for gradient accumulation (GA)"""

import functools
import os

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from flax import nnx

from maxtext.common.common_types import ShardMode
from maxtext.layers.moe import load_balance_updates_from_counts
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils.sharding import maybe_shard_with_name


_TE_PEEL_AUX_KEY = "_te_dense_pregather_peel_stacks"


def gradient_accumulation_loss_and_grad(
    _loss_fn,
    config,
    model,
    params,
    params_shardings,
    data,
    dropout_rng,
):
  """
  Calculates gradients using gradient accumulation.

  This function computes the gradient of `_loss_fn` over multiple microbatches
  and accumulates them before returning a single, averaged gradient. It uses
  `jax.lax.scan` for efficient accumulation on device.

  It also supports a `shard_optimizer_over_data` mode (e.g., ZeRO-1) where
  parameters are cast to bf16 and sharded *before* the accumulation loop
  to perform the all-gather in lower precision.

  Args:
      _loss_fn: The loss function to differentiate. Its signature is expected
          to be: `(model, config, data, dropout_rng, params, *extra_args, is_train=True)`.
      config: Model and training configuration object. Must contain
          `gradient_accumulation_steps` and `shard_optimizer_over_data`.
      model: The model module.
      params: The model parameters (PyTree). This is only used for Linen. For NNX,
          we can get the params from the model.
      params_shardings: The sharding constraints for the parameters (PyTree).
      data: A PyTree of batched data. The leading dimension is assumed
          to be the total batch size (microbatch_size * num_accumulations).
      dropout_rng: JAX PRNGKey for dropout.

  Returns:
      A tuple containing:
      - total_loss (Array): The mean loss, averaged over all microbatches.
      - final_aux (PyTree): Auxiliary outputs, summed across microbatches.
      - raw_grads (PyTree): The accumulated and averaged gradients.
  """

  def _maybe_shard_with_name(inputs, sharding_names):
    """Wrapper of maybe_shard_with_name with fixed shard_mode"""
    return maybe_shard_with_name(inputs, sharding_names, config.shard_mode, debug_sharding=config.debug_sharding)

  is_nnx = isinstance(model, nnx.Module)

  # For ZeRO-1 + GA, read the resolved "data" axis size from the mesh rather than
  # config.ici_data_parallelism, which may be -1 (auto-fill) and resolves to 1 when
  # FSDP already consumes every device — in which case data parallelism is not active.
  param_mesh = jax.tree.leaves(params_shardings)[0].mesh
  data_parallel_active = config.shard_mode == ShardMode.EXPLICIT and param_mesh.shape.get("data", 1) > 1
  if data_parallel_active:
    # reduced/unreduced PartitionSpecs are rejected inside a jax.lax.scan carry: scan
    # traces its body against an AbstractMesh whose axis types are all Auto, and the
    # annotations require Explicit axes. Keep plain params_shardings in the carry and
    # apply the data-parallel all-reduce to the gradients after the scan instead.
    ga_params_shardings = params_shardings
    grad_shardings = params_shardings
  else:
    ga_params_shardings = grad_shardings = params_shardings

  if is_nnx:
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

  # When using Zero-1 optimizer sharding, cast params to lower precision and apply sharding constraints
  # so that all-gather is done once in the lower precision before the gradient accumulation loop
  if config.shard_optimizer_over_data:

    def convert_to_bf16(param):
      if param.dtype == jnp.float32:
        return param.astype(jnp.bfloat16)
      return param

    ga_params = jax.tree_util.tree_map(convert_to_bf16, params)
  else:
    ga_params = params

  ga_params = jax.tree.map(_maybe_shard_with_name, ga_params, ga_params_shardings)

  # Under manual GA, _loss_fn returns the token-summed xent (plus aux terms scaled by the microbatch token count), so
  # differentiating it directly seeds the backward pass with 1 where the GA=1 loss (xent_sum / W) seeds it with 1/W.
  # Every backward cotangent is then about W times its GA=1 value. A static (fixed-range) fp8 calibration of the
  # backward cotangents (e.g. bwd_quantization_calibration_method=fixed,0.01) is sized for the GA=1 magnitude and
  # saturates, which distorts the gradient. Scale the differentiated loss by 1/S, with S the static global-batch
  # token capacity, so the cotangents carry the GA=1 magnitude, and fold S back into the final division below.
  # The accumulated gradient is mathematically unchanged: sum_i grad(L_i) / W.
  use_tunix_ga = getattr(config, "use_tunix_gradient_accumulation", False)
  logical_batch = getattr(config, "logical_global_batch_size_to_train_on", None)
  batch_size = logical_batch if isinstance(logical_batch, int) else getattr(config, "global_batch_size_to_train_on", 0)
  token_capacity = batch_size * getattr(config, "max_target_length", 0)
  loss_scale = 1.0 / float(token_capacity) if (token_capacity > 0 and not use_tunix_ga) else 1.0

  # functools.wraps keeps _loss_fn's signature visible, which nnx.value_and_grad needs to resolve is_train=.
  @functools.wraps(_loss_fn)
  def _scaled_loss_fn(*args, **kwargs):
    loss, aux = _loss_fn(*args, **kwargs)
    if te_peel_active[0]:
      # S2 peel: hand the layer scans' emitted gathered FP8 stacks out of value_and_grad as (non-differentiated) aux.
      from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

      aux = dict(aux)
      aux[_TE_PEEL_AUX_KEY] = te_prequant.emitted()
    return loss * loss_scale, aux

  te_peel_active = [False]  # S2 peel: set while tracing the peeled microbatch

  if is_nnx:
    grad_func = nnx.value_and_grad(_scaled_loss_fn, argnums=0, has_aux=True)
  else:
    grad_func = jax.value_and_grad(_scaled_loss_fn, argnums=4, has_aux=True)

  # Local dense grads (te_dense_local_grad_accum): microbatches 0..GA-2 differentiate w.r.t. the model *and* the
  # per-device sinks (their cotangents are the unreduced per-device wgrad partials of the S1 dense weights; the dense
  # kernels get zero); the peeled last microbatch reads the accumulated partials and reduce-scatters per layer.
  # Explicit signature (nnx.value_and_grad must resolve is_train= to a position; *args/**kwargs cannot).
  def _lg_accum_loss_fn(model, sinks, config, data, dropout_rng, params, sparsity_state=None, is_train=True):
    from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

    with te_prequant.local_grad_scope("accum", param_mesh, sinks):
      return _scaled_loss_fn(model, config, data, dropout_rng, params, sparsity_state, is_train=is_train)

  grad_func_lg_accum = nnx.value_and_grad(_lg_accum_loss_fn, argnums=(0, 1), has_aux=True) if is_nnx else None

  # S1 (te_dense_prequantize_once): quantize the scanned layers' TE dense weights once per step, here, before the
  # GA loop; the microbatches read them through te_prequant.step_scope (non-differentiated scan inputs).
  te_step_prequant = None
  if is_nnx and getattr(config, "te_dense_prequantize_once", False):
    from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

    te_step_prequant = te_prequant.stop_gradient(te_prequant.compute_step_prequant(model, ga_params, config))
    if getattr(config, "te_dense_local_grad_accum", False) and config.gradient_accumulation_steps > 1:
      # Local dense grads: materialize the sharded FP8 stacks here. Without the barrier XLA moved the FP8 cast of the
      # S1 stacks behind the S2 all-gather and gathered the f32 stacks instead (25 GiB of collective memory at 32n).
      te_step_prequant = jax.lax.optimization_barrier(te_step_prequant)
  # S2/M1 (te_dense_pregather_once): all-gather those FP8 stacks once, here (replicated over the whole mesh), and
  # hold them through every pass of every microbatch; the layers keep their slices replicated (no per-layer AG).
  te_pregather_mesh = None
  te_peel = False
  if te_step_prequant is not None and getattr(config, "te_dense_pregather_once", False):
    te_pregather_mesh = param_mesh
    te_peel = getattr(config, "te_dense_pregather_mode", "bulk") == "peel" and config.gradient_accumulation_steps > 1
    if not te_peel:
      te_step_prequant = te_prequant.pregather(te_step_prequant, te_pregather_mesh)
  te_local_grad = (
      is_nnx
      and te_step_prequant is not None
      and getattr(config, "te_dense_local_grad_accum", False)
      and config.gradient_accumulation_steps > 1
  )
  te_lg_sinks0 = None
  if te_local_grad:
    from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

    te_lg_sinks0 = te_prequant.make_sinks(te_step_prequant, param_mesh, jnp.dtype(config.grad_dtype))

  def accumulate_gradient(acc_grad_and_loss, data):
    if te_step_prequant is not None:
      from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

      with te_prequant.step_scope(te_step_prequant, te_pregather_mesh):
        return _accumulate_gradient(acc_grad_and_loss, data)
    return _accumulate_gradient(acc_grad_and_loss, data)

  def _accumulate_gradient(acc_grad_and_loss, data, lg_final=False):
    ga_params = acc_grad_and_loss["ga_params"]
    loop_unroll_ctx = max_utils.model_loop_unroll_context(config)
    if is_nnx:
      # Reconstruct the model using the fixed parameters (ga_params)
      # and the advancing non-parameter state (RNGs) from the carry.
      local_model = nnx.merge(graphdef, ga_params, acc_grad_and_loss["rest_state"], copy=True)
      if te_local_grad and not lg_final:
        with loop_unroll_ctx:
          (_, aux), (cur_batch_gradient, sink_grad) = grad_func_lg_accum(
              local_model, acc_grad_and_loss["te_lg_acc"], config, data, None, None, is_train=True
          )
        acc_grad_and_loss["te_lg_acc"] = jax.tree_util.tree_map(
            lambda a, g: a + g.astype(a.dtype), acc_grad_and_loss["te_lg_acc"], sink_grad
        )
      elif te_local_grad:
        from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

        with loop_unroll_ctx, te_prequant.local_grad_scope("final", param_mesh, acc_grad_and_loss["te_lg_acc"]):
          (_, aux), cur_batch_gradient = grad_func(local_model, config, data, None, None, is_train=True)
      else:
        with loop_unroll_ctx:
          (_, aux), cur_batch_gradient = grad_func(local_model, config, data, None, None, is_train=True)
      _, _, next_rest_state = nnx.split(local_model, nnx.Param, ...)
      acc_grad_and_loss["rest_state"] = next_rest_state
    else:
      rng = (
          jax.random.fold_in(dropout_rng, acc_grad_and_loss["total_weights"].astype(jnp.int32))
          if dropout_rng is not None
          else None
      )
      with loop_unroll_ctx:
        (_, aux), cur_batch_gradient = grad_func(model, config, data, rng, ga_params, is_train=True)
    acc_grad_and_loss["loss"] += aux["xent_sum"] + aux.get("dpo_loss", 0.0)
    acc_grad_and_loss["moe_lb_loss"] += aux["moe_lb_loss"]
    acc_grad_and_loss["indexer_loss"] += aux["indexer_loss"]
    acc_grad_and_loss["mtp_loss"] += aux["mtp_loss"]
    acc_grad_and_loss["grad"] = jax.tree_util.tree_map(lambda x, y: x + y, cur_batch_gradient, acc_grad_and_loss["grad"])
    acc_grad_and_loss["total_weights"] += aux["total_weights"]
    return acc_grad_and_loss, aux

  def reshape_to_microbatch_accumulations(batch_arr):
    """Reshape global batch to microbatches, assuming batch axis is leading."""
    num_microbatches = config.gradient_accumulation_steps
    microbatch_shape = (batch_arr.shape[0] // num_microbatches, num_microbatches) + batch_arr.shape[1:]
    reshaped_batch_arr = jnp.reshape(batch_arr, microbatch_shape)
    return jnp.swapaxes(reshaped_batch_arr, 0, 1)

  data = jax.tree_util.tree_map(reshape_to_microbatch_accumulations, data)
  init_grad = jax.tree_util.tree_map(jnp.zeros_like, ga_params)
  init_grad = jax.tree.map(_maybe_shard_with_name, init_grad, grad_shardings)
  init_grad_and_loss = {
      "loss": 0.0,  # accumulates xent_sum across microbatches
      "grad": init_grad,
      "total_weights": 0,
      "moe_lb_loss": 0.0,
      "indexer_loss": 0.0,
      "mtp_loss": 0.0,
      "ga_params": ga_params,
  }
  if is_nnx:
    init_grad_and_loss["rest_state"] = rest  # pyrefly: ignore[unbound-name]
  if te_local_grad:
    init_grad_and_loss["te_lg_acc"] = te_lg_sinks0
    # The last microbatch is peeled out of the GA loop (it reduce-scatters the dense grads).
    data_last = jax.tree_util.tree_map(lambda x: x[-1], data)
    data = jax.tree_util.tree_map(lambda x: x[:-1], data)
  n_loop = config.gradient_accumulation_steps - (1 if te_local_grad else 0)

  if te_peel:
    # S2 peel (te_dense_pregather_mode=peel): microbatch 0 runs outside the GA loop. Its forward layer scans gather
    # each layer's FP8 dense weights per layer (pipelined, overlapped with the layer compute, as without S2) and emit
    # the gathered slices as stacked scan outputs; its backward reads them as scan residuals (no re-gather). The
    # remaining microbatches run in the normal GA loop on that held, replicated stack (no dense all-gather at all).
    from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

    data0 = jax.tree_util.tree_map(lambda x: x[0], data)
    data_rest = jax.tree_util.tree_map(lambda x: x[1:], data)
    te_peel_active[0] = True
    try:
      with te_prequant.step_scope(te_step_prequant, te_pregather_mesh, emit=True):
        grad_and_loss0, aux0 = _accumulate_gradient(init_grad_and_loss, data0)
    finally:
      te_peel_active[0] = False
    aux0 = dict(aux0)
    held = aux0.pop(_TE_PEEL_AUX_KEY)
    missing = set(te_step_prequant) - set(held)
    if missing:
      raise ValueError(f"te_dense_pregather_mode=peel: no gathered stack emitted for {sorted(missing)}")
    held = te_prequant.stop_gradient(held)
    # Without a barrier the remaining GA loop (trip count 1 at GA 2, which XLA inlines) is free to start microbatch
    # 1's forward before microbatch 0's backward is done, keeping both microbatches' activations live (+30 GiB LHS on
    # the 1-node proxy). The barrier makes microbatch 1 wait for microbatch 0's gradients, as the GA while loop does.
    # MAXTEXT_TE_PEEL_BARRIER (default 'all'): 'all' ties every microbatch-0 output (gradients, loss terms) together
    # with the held stack and the remaining data, so microbatch 1 cannot start before microbatch 0's backward is done.
    # Cost: XLA's while-loop accumulator folding does not look through the barrier, so microbatch 1's layer-scan
    # gradients are not folded into microbatch 0's (two slots of the stacked weight-gradient accumulators; +9.5 GiB in
    # the 32n mock compile vs bulk). 'embed' (only the token-embedding gradient) / 'nonlayer' (all but the scanned
    # layer stacks) keep folding but the 32n mock compile then holds a second microbatch's activations (LHS at the
    # limit, 191.05 GiB); 'none' drops the barrier (+30 GiB on the 1-node proxy). Experimental knobs, job 1727579.
    barrier_mode = os.environ.get("MAXTEXT_TE_PEEL_BARRIER", "all")
    if barrier_mode == "all":
      # Local dense grads: keep the (full-size) local accumulator out of the barrier so that XLA's accumulator folding
      # still updates it in place in the GA loop (inside the barrier it got a second 22.6 GiB slot at 32n).
      lg_acc0 = grad_and_loss0.pop("te_lg_acc", None)
      grad_and_loss0, held, data_rest = jax.lax.optimization_barrier((grad_and_loss0, held, data_rest))
      if lg_acc0 is not None:
        grad_and_loss0["te_lg_acc"] = lg_acc0
    elif barrier_mode in ("embed", "nonlayer"):
      flat, treedef = jax.tree_util.tree_flatten_with_path(grad_and_loss0["grad"])
      if barrier_mode == "embed":
        sel = [i for i, (path, _) in enumerate(flat) if "token_embedder" in jax.tree_util.keystr(path)]
      else:  # every gradient except the scanned layer stacks' (those are the ones accumulator folding rewrites)
        sel = [i for i, (path, _) in enumerate(flat) if "_layers" not in jax.tree_util.keystr(path)]
      if not sel:
        raise ValueError("te_dense_pregather_mode=peel: no token_embedder gradient found for the barrier")
      leaves = [v for _, v in flat]
      tied, held, data_rest = jax.lax.optimization_barrier(([leaves[i] for i in sel], held, data_rest))
      for i, v in zip(sel, tied):
        leaves[i] = v
      grad_and_loss0["grad"] = jax.tree_util.tree_unflatten(treedef, leaves)
    max_logging.log(
        "te_dense_pregather_mode=peel: microbatch 0 peeled; held gathered stacks "
        + str({k: len(v) for k, v in held.items()})
    )

    def accumulate_gradient_rest(acc_grad_and_loss, data):
      with te_prequant.step_scope(held, te_pregather_mesh):
        return _accumulate_gradient(acc_grad_and_loss, data)

    if n_loop > 1:
      grad_and_loss, aux_rest = jax.lax.scan(accumulate_gradient_rest, grad_and_loss0, data_rest, length=n_loop - 1)
      aux = jax.tree.map(lambda a, b: jnp.concatenate([jnp.asarray(a)[None], b], axis=0), aux0, aux_rest)
    else:
      grad_and_loss = grad_and_loss0
      aux = jax.tree.map(lambda a: jnp.asarray(a)[None], aux0)
    te_last_prequant = held
  else:
    grad_and_loss, aux = jax.lax.scan(accumulate_gradient, init_grad_and_loss, data, length=n_loop)
    te_last_prequant = te_step_prequant
  if te_local_grad:
    from maxtext.layers import te_prequant  # pylint: disable=import-outside-toplevel

    # Peeled last microbatch: its backward layer scans add the accumulated per-device partials to the current wgrad
    # and reduce-scatter per layer (pipelined by XLA like today's per-microbatch RS). The barrier keeps its forward
    # from starting before the loop's accumulation is done (only the local accumulators and the loss are tied, so
    # the other gradients stay visible to XLA's accumulator folding).
    tied = (grad_and_loss["te_lg_acc"], grad_and_loss["loss"])
    tied, data_last = jax.lax.optimization_barrier((tied, data_last))
    grad_and_loss["te_lg_acc"], grad_and_loss["loss"] = tied
    with te_prequant.step_scope(te_last_prequant, te_pregather_mesh):
      grad_and_loss, aux_last = _accumulate_gradient(grad_and_loss, data_last, lg_final=True)
    grad_and_loss.pop("te_lg_acc")
    aux = jax.tree.map(lambda a, b: jnp.concatenate([a, jnp.asarray(b)[None]], axis=0), aux, aux_last)
    max_logging.log(
        f"te_dense_local_grad_accum: {n_loop} microbatch(es) accumulate local dense grads, last one peeled (RS)"
    )
  has_weights = grad_and_loss["total_weights"] > 0
  denominator = jnp.maximum(grad_and_loss["total_weights"], 1)
  loss = (
      grad_and_loss["loss"] / denominator
      + grad_and_loss["moe_lb_loss"] / config.gradient_accumulation_steps
      + grad_and_loss["indexer_loss"] / config.gradient_accumulation_steps
      + grad_and_loss["mtp_loss"] / config.gradient_accumulation_steps
  )
  loss = jnp.where(has_weights, loss, 0.0)
  raw_grads = grad_and_loss["grad"]
  if data_parallel_active:
    # Mark the gradients unreduced over the "data" axis now that we're outside the
    # scan; this triggers the cross-replica all-reduce. The annotation can't live in
    # the scan carry (see above), so it's applied here instead.
    unreduced_shardings = jax.tree.map(update_sharding_for_unreduced, params_shardings)
    raw_grads = jax.tree.map(_maybe_shard_with_name, raw_grads, unreduced_shardings)
  raw_grads = jax.tree.map(_maybe_shard_with_name, raw_grads, params_shardings)
  divisor = config.gradient_accumulation_steps if use_tunix_ga else denominator * loss_scale
  raw_grads = jax.tree_util.tree_map(
      lambda arr: jnp.where(has_weights, (arr / divisor).astype(arr.dtype), jnp.zeros_like(arr)),
      raw_grads,
  )
  if os.environ.get("MAXTEXT_GA_GRAD_CHECKSUM", "0") == "1":
    # Debug (job 1728853): per-leaf gradient checksums (L2 norm and a fixed pseudo-random projection, f32), printed
    # every step, to compare the gradients of two configurations directly (e.g. local dense grads on vs off).
    for path, g in jax.tree_util.tree_flatten_with_path(raw_grads)[0]:
      gf = g.astype(jnp.float32).reshape(-1)
      proj = jnp.sin(jnp.arange(gf.shape[0], dtype=jnp.float32) * 0.7071 + 0.3)
      stride = max(1, gf.shape[0] // 64)
      jax.debug.print(
          "GRADCHK " + jax.tree_util.keystr(path) + " norm={n:.6e} proj={p:.6e} sample={s}",
          n=jnp.sqrt(jnp.sum(gf * gf)),
          p=jnp.sum(gf * proj),
          s=gf[::stride][:64],
      )
  scanned_aux = aux
  aux = jax.tree.map(lambda x: jnp.sum(x, axis=0), aux)  # pytype: disable=module-attr
  # The auxiliary losses are per-microbatch means; the step's value is their mean over microbatches (as in `loss`
  # above), not their sum, so the logged learning/{moe_lb,indexer,mtp}_loss match GA=1.
  for key in ("moe_lb_loss", "indexer_loss", "mtp_loss"):
    if key in aux:
      aux[key] = aux[key] / config.gradient_accumulation_steps
  if getattr(config, "routed_bias", False) and getattr(config, "routed_bias_update_rate", 0.0) > 0.0:
    # RoutedMoE emits raw per-microbatch int32 expert counts when gradient_accumulation_steps > 1;
    # convert the counts summed across microbatches into a single full-batch sign() update.
    def finalize_bias(counts):
      if isinstance(counts, jax.Array) and jnp.issubdtype(counts.dtype, jnp.integer):
        return load_balance_updates_from_counts(counts, config.num_experts, config.routed_bias_update_rate)
      return counts

    for key in ("moe_bias_updates", "mtp_moe_bias_updates"):
      if aux.get(key) is not None:
        aux[key] = jax.tree.map(finalize_bias, aux[key])
    if "intermediate_outputs" in aux:
      aux["intermediate_outputs"] = jax.tree_util.tree_map_with_path(
          lambda path, val: (
              finalize_bias(val) if path and getattr(path[-1], "key", None) == "moe_bias_updates" else val
          ),
          aux["intermediate_outputs"],
      )
  if "te_moe_capacity_overflow" in scanned_aux:
    aux["te_moe_capacity_overflow"] = jnp.any(scanned_aux["te_moe_capacity_overflow"], axis=0)
    aux["te_moe_max_total_recv_tokens"] = jnp.max(scanned_aux["te_moe_max_total_recv_tokens"], axis=0)
    aux["te_moe_recv_capacity_per_rank"] = jnp.min(scanned_aux["te_moe_recv_capacity_per_rank"], axis=0)
  if "moe_required_rbf" in scanned_aux:
    # log_required_ragged_buffer_factor probe: the step needs the largest factor over microbatches.
    aux["moe_required_rbf"] = jnp.max(scanned_aux["moe_required_rbf"], axis=0)
  if "moe_max_load_ratio" in scanned_aux:
    aux["moe_max_load_ratio"] = jnp.max(scanned_aux["moe_max_load_ratio"], axis=0)
    aux["moe_max_load_ratio_mean"] = jnp.mean(scanned_aux["moe_max_load_ratio_mean"], axis=0)

  if is_nnx:
    nnx.update(model, grad_and_loss["rest_state"])

  return loss, aux, raw_grads


# GA helper functions
def update_sharding_for_reduced(sharding: NamedSharding) -> NamedSharding:
  """
  Add reduced on data axis of given NamedSharding
  """
  return sharding.update(spec=sharding.spec.update(reduced={"data"}))


def update_sharding_for_unreduced(sharding: NamedSharding) -> NamedSharding:
  """
  Add unreduced on data axis of given NamedSharding
  """
  return sharding.update(spec=sharding.spec.update(unreduced={"data"}))
