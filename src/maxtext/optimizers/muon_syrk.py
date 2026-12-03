"""(copied from job 4005799 kernels/syrk_pallas.py) Batched SYRK-like X X^T for Blackwell (JAX Pallas Mosaic-GPU), job 4005799 best-effort experiment.

Adapted from jax/experimental/pallas/ops/gpu/blackwell_matmul_mgpu.py (JAX 0.12.2): out[b] = x[b] @ x[b]^T, but only
the tiles (i, j) with i <= j (upper triangle incl. diagonal) are computed and stored; the lower tiles of the output
are left unwritten (garbage) -> the caller mirrors (`mirror_upper`, can be fused into the consumer's elementwise op).
The RHS tile is the row block j of x itself, used transposed from SMEM (no materialized x^T).
Usage: python3 kernels/syrk_pallas.py   (self-test + timing vs XLA/cuBLAS on [B,2048,4096] and [B,2048,2048])
"""

import dataclasses, functools, os, statistics, sys
import jax
from jax import lax
import jax.numpy as jnp
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
from jax.experimental.mosaic.gpu import profiler
import numpy as np


@dataclasses.dataclass(frozen=True)
class Cfg:
  tile: int = 128  # square output tile (tile_m == tile_n)
  tile_k: int = 64
  max_concurrent_steps: int = 4
  epilogue_tile_n: int = 32
  collective: bool = False  # 2-CTA cluster: square tile = 2*tile (each CTA: tile rows x 2*tile cols of the output)
  write_lower: bool = False  # also store the transposed tile at (j, i) -> full symmetric output, no mirror pass


def syrk_upper(x, cfg: Cfg = Cfg()):
  dtype = x.dtype
  bsz, m, k = x.shape
  block, tile_k, epi = cfg.tile, cfg.tile_k, cfg.epilogue_tile_n
  coll = cfg.collective
  tile = block * (2 if coll else 1)  # square output tile of one cluster
  assert m % tile == 0 and k % tile_k == 0
  T = m // tile
  n_tri = T * (T + 1) // 2
  k_iters = k // tile_k
  steps = cfg.max_concurrent_steps
  swizzle = plgpu.find_swizzle(tile_k * jnp.dtype(dtype).itemsize * 8)
  swz = swizzle // jnp.dtype(dtype).itemsize
  transforms = (plgpu.TilingTransform((8, swz)), plgpu.SwizzleTransform(swizzle))
  out_swizzle = plgpu.find_swizzle(epi * jnp.dtype(dtype).itemsize * 8)
  out_swz = out_swizzle // jnp.dtype(dtype).itemsize
  out_transforms = (plgpu.TilingTransform((8, out_swz)), plgpu.SwizzleTransform(out_swizzle))
  # row offsets of the upper-triangle enumeration: tiles of row i are t in [off(i), off(i+1))
  offs = [i * T - i * (i - 1) // 2 for i in range(T + 1)]
  TMA_WARP, MMA_WARP, COMPUTE_WG, STORE_WG = 0, 1, 0, 1

  def kernel(
      x_gmem,
      out_gmem,
      a_smem,
      b_smem,
      acc_tmem,
      acc_smem,
      acc_smem_t,
      ab_tma_barrier,
      store_done_barrier,
      mma_done_barrier,
      consumed_barrier,
  ):
    wg_idx = lax.axis_index("wg")
    cidx = lax.axis_index("x")
    is_lead = cidx == 0

    @plgpu.dynamic_scheduling_loop(grid_names=("lin",), thread_axis="wg", cluster_axes=("x",) if coll else ())
    def loop(info: plgpu.NDLoopInfo):
      (lin,) = info.index
      local_index = info.local_index
      b = lin // n_tri
      t = lin % n_tri
      i = jnp.int32(0)
      for r in range(1, T):
        i = i + (t >= offs[r]).astype(jnp.int32)
      off_i = i * T - (i * (i - 1)) // 2
      j = i + (t - off_i)
      slice_m = pl.ds(i * tile, tile)  # cluster-level rows (TMA partitions them over the 2 CTAs in collective mode)
      slice_bn = pl.ds(j * tile, tile)  # cluster-level rows of x used as the (transposed) B operand
      slice_n = pl.ds(j * tile, tile)
      slice_m_cta = pl.ds(i * tile + cidx * block, block) if coll else slice_m
      acc_slot = lax.rem(local_index, jnp.int32(2))

      @pl.when(wg_idx == COMPUTE_WG)
      def _():
        @plgpu.warp_map
        def _per_warp(warp_id):
          @pl.when(warp_id == TMA_WARP)
          def _memory():
            def body(ki, _):
              slice_k = pl.ds(ki * tile_k, tile_k)
              slot = lax.rem(ki, steps)

              @pl.when(jnp.logical_or(ki >= steps, local_index > 0))
              def _():
                plgpu.barrier_wait(consumed_barrier.at[slot])

              if coll:
                plgpu.copy_gmem_to_smem(
                    x_gmem.at[b, slice_m, slice_k],
                    a_smem.at[slot],
                    ab_tma_barrier.at[slot],
                    leader_tracked=plgpu.CopyPartition.PARTITIONED(0),
                    collective_axes="x",
                )
                plgpu.copy_gmem_to_smem(
                    x_gmem.at[b, slice_bn, slice_k],
                    b_smem.at[slot],
                    ab_tma_barrier.at[slot],
                    leader_tracked=plgpu.CopyPartition.PARTITIONED(0),
                    collective_axes="x",
                )
              else:
                plgpu.copy_gmem_to_smem(x_gmem.at[b, slice_m, slice_k], a_smem.at[slot], ab_tma_barrier.at[slot])
                plgpu.copy_gmem_to_smem(x_gmem.at[b, slice_bn, slice_k], b_smem.at[slot], ab_tma_barrier.at[slot])

            lax.fori_loop(0, k_iters, body, None)

          @pl.when(jnp.logical_and(warp_id == MMA_WARP, local_index > 1))
          def _wait_store():
            plgpu.barrier_wait(store_done_barrier.at[acc_slot])

          @pl.when(jnp.logical_and(warp_id == MMA_WARP, is_lead))
          def _compute():
            def body(ki, _):
              slot = lax.rem(ki, steps)
              plgpu.barrier_wait(ab_tma_barrier.at[slot])
              acc_slice = acc_tmem.at[:, pl.ds(acc_slot * tile, tile)]
              plgpu.tcgen05_mma(
                  acc_slice,
                  a_smem.at[slot],
                  b_smem.at[slot].T,
                  consumed_barrier.at[slot],
                  accumulate=(ki > 0),
                  collective_axis="x" if coll else None,
              )

              @pl.when(ki >= k_iters - 1)
              def _():
                plgpu.tcgen05_commit_arrive(mma_done_barrier.at[acc_slot], collective_axis="x" if coll else None)

            lax.fori_loop(0, k_iters, body, None)

      @pl.when(wg_idx == STORE_WG)
      def _():
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        plgpu.barrier_wait(mma_done_barrier.at[acc_slot])
        acc_slot_ref = acc_tmem.at[:, pl.ds(acc_slot * tile, tile)]
        out_tile = out_gmem.at[b, slice_m_cta, slice_n]  # this CTA: its `block` rows x full `tile` cols
        for ni in range(tile // epi):
          s = acc_smem.at[ni % 2]
          cs = pl.ds(ni * epi, epi)
          v = plgpu.async_load_tmem(acc_slot_ref.at[:, cs]).astype(dtype)
          s[...] = v
          if cfg.write_lower:
            # transposed copy of this [block, epi] chunk -> out[j*tile + ni*epi :+epi, i*tile + cidx*block :+block].
            # Unconditional: on diagonal tiles it rewrites identical (symmetric) values.
            ts = acc_smem_t.at[ni % 2]
            plgpu.store(ts.transpose((1, 0)), plgpu.layout_cast(v, plgpu.Layout.TCGEN05_TRANSPOSED), optimized=False)
          plgpu.commit_smem()
          plgpu.copy_smem_to_gmem(s, out_tile.at[:, cs])
          if cfg.write_lower:
            row0 = j * tile + ni * epi
            col0 = i * tile + cidx * block if coll else i * tile
            plgpu.copy_smem_to_gmem(ts, out_gmem.at[b, pl.ds(row0, epi), pl.ds(col0, block)])
            plgpu.wait_smem_to_gmem(2, wait_read_only=True)
          else:
            plgpu.wait_smem_to_gmem(1, wait_read_only=True)
        plgpu.wait_load_tmem()
        plgpu.barrier_arrive(store_done_barrier.at[acc_slot])

  if coll:
    store_done = plgpu.ClusterBarrier(collective_axes=("x",), num_arrivals=1, num_barriers=2, orders_tensor_core=True)
  else:
    store_done = plgpu.Barrier(num_arrivals=1, num_barriers=2, orders_tensor_core=True)
  f = plgpu.kernel(
      kernel,
      out_type=jax.ShapeDtypeStruct((bsz, m, m), dtype),
      grid=(bsz * n_tri,),
      grid_names=("lin",),
      num_threads=2,
      thread_name="wg",
      cluster_names=("x",),
      cluster=(1 + coll,),
      compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup),
      scratch_types=dict(
          a_smem=plgpu.SMEM((steps, block, tile_k), dtype, transforms=transforms),
          b_smem=plgpu.SMEM((steps, block, tile_k), dtype, transforms=transforms),
          acc_tmem=plgpu.TMEM((block, tile * 2), jnp.float32, collective=coll),
          acc_smem=plgpu.SMEM((2, block, epi), dtype, transforms=out_transforms),
          acc_smem_t=plgpu.SMEM((2, epi, block), dtype),
          ab_tma_barrier=plgpu.Barrier(num_arrivals=2, num_barriers=steps),
          store_done_barrier=store_done,
          mma_done_barrier=plgpu.Barrier(num_arrivals=1, num_barriers=2, orders_tensor_core=True),
          consumed_barrier=plgpu.Barrier(num_arrivals=1, num_barriers=steps, orders_tensor_core=True),
      ),
  )
  return f(x)


def mirror_upper(c, tile):
  """Full symmetric matrix from the upper tiles (tile-granular mask; XLA fuses this into the consumer)."""
  m = c.shape[-1]
  ti = jnp.arange(m) // tile
  mask = ti[:, None] <= ti[None, :]
  return jnp.where(mask, c, jnp.swapaxes(c, -1, -2))


# 2-CTA, 256x256 square tiles, upper tiles computed, each also stored transposed -> full symmetric output.
DEFAULT_CFG = Cfg(128, 64, 6, 32, True, True)


def mirror_tile(cfg: Cfg = DEFAULT_CFG):
  return cfg.tile * (2 if cfg.collective else 1)


def _ok_shape(m, k, cfg):
  return m % mirror_tile(cfg) == 0 and k % cfg.tile_k == 0 and m >= 512


def syrk_full_or_none(x, flat_sharding, cfg: Cfg | None = None):
  """x: [B, m, k] bf16 -> full x x^T [B, m, m] via the Pallas kernel run per device under shard_map over the batch
  sharding of `flat_sharding` ([batch_axes, None, None]); returns None if not applicable (sharded matrix dims, odd
  shapes, non-bf16) so the caller falls back to XLA. MUON_NS_SYRK=mirror selects the variant measured as S1 (upper tiles
  only + XLA mirror pass); any other truthy value the transposed-store variant (S2)."""
  if cfg is None:
    cfg = dataclasses.replace(DEFAULT_CFG, write_lower=os.environ.get("MUON_NS_SYRK", "1") != "mirror")
  if x.dtype != jnp.bfloat16 or x.ndim != 3 or not _ok_shape(x.shape[-2], x.shape[-1], cfg):
    return None

  def local(xl):
    c = syrk_upper(xl, cfg)
    return c if cfg.write_lower else mirror_upper(c, mirror_tile(cfg))

  if flat_sharding is None:
    return local(x)
  spec = list(flat_sharding.spec) + [None] * (3 - len(flat_sharding.spec))
  if any(s not in (None, ()) for s in spec[1:]):
    return None
  ps = jax.sharding.PartitionSpec(spec[0], None, None)
  return jax.shard_map(local, mesh=flat_sharding.mesh, in_specs=ps, out_specs=ps, check_vma=False)(x)
