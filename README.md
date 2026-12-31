# Hand-written CUDA causal attention vs JAX on one NVIDIA T4

A FlashAttention-2-style causal self-attention kernel (forward and backward), written directly with
`mma.sync` tensor-core instructions and `ldmatrix`, timed against JAX on the same GPU, in the same
process, on the same inputs. A plain C (CPU) version of the same math is included as a baseline.

**Result:** on a single T4 (Kaggle), the kernel is **4.2–4.9× faster than JAX forward** and
**2.4–2.5× faster forward + backward**, at sequence lengths 256–4096, with gradients as accurate
as JAX's. At 4096 tokens JAX runs out of GPU memory for forward + backward; the kernel does not.

> **Important caveat.** On a T4 (compute capability 7.5), JAX only has its standard XLA path.
> Its fused options refuse to run: cuDNN attention (`implementation='cudnn'`) and the Pallas
> Triton flash-attention kernel both require Ampere (sm_80) or newer. So this compares a fused
> flash kernel against XLA's unfused attention. On an A100/H100 the result may well be different.

## Setup

| | |
|---|---|
| GPU | NVIDIA Tesla T4 (Kaggle "GPU T4 x2", one GPU used), 70 W power cap |
| Software | JAX 0.11.1 (CUDA, preinstalled on Kaggle), CUDA 12 `nvcc -O3 -arch=sm_75` |
| Problem | causal self-attention, fp16 in/out, head size 64, 12 heads, scale 1/8 |
| Shapes | 16,384 tokens per call: (B, T) = (64, 256), (32, 512), (16, 1024), (8, 2048), (4, 4096) |
| Layout | (batch, seq, heads, head_dim), as `jax.nn.dot_product_attention` uses |

The kernel is built as a shared library and called through `ctypes` from the same Python process
as JAX, so both use the same GPU and the same input arrays.

## Implementations

**Ours (`attn_bench.cu`)**
- **v1**: earlier WMMA flash kernels (two-pass forward, dQ by `atomicAdd`), kept for comparison.
- **v2**: `mma.sync.m16n8k8` + `ldmatrix`, FlashAttention-2 layout. The score tile stays in
  registers: the accumulator layout of `Q Kᵀ` is the operand layout of `P V`. Single-pass online
  softmax, heaviest query blocks scheduled first. Backward per 64-key block with dQ by `atomicAdd`.
- **v4**: v2's forward; backward split into a dK/dV kernel and a dQ kernel. No atomics, no fp32
  dQ buffer, half the shared memory per block (2 blocks/SM instead of 1).
- **v5**: v4 with the two backward kernels on two CUDA streams.

**JAX (all jitted; the fastest that runs is the opponent at each size)**
- `plain_fp16`: einsum → scale → causal mask → softmax → einsum, all fp16
- `plain_f32softmax`: the same with fp32 scores and softmax
- `jax.nn.dot_product_attention(..., implementation='xla')`
- `implementation='cudnn'` and Pallas `mha`: refuse to run on sm_75 (see caveat)

`plain_fp16` was the fastest JAX option at every size.

**Plain C (`attn_c.c`)**: the same forward and backward in fp32, OpenMP over (batch, head), on
Kaggle's 4-core CPU.

## Correctness

Relative error ‖x − ref‖ / ‖ref‖ against an fp32 reference built from the same fp16 inputs
(B=2, T=1024, H=12), for (output, dQ, dK, dV):

| | o | dq | dk | dv |
|---|---|---|---|---|
| ours v2 / v4 / v5 | 2.5e-4 | 3.1e-4 | 3.1e-4 | 2.9e-4 |
| JAX plain_f32softmax | 2.8e-4 | 2.9e-4 | 3.0e-4 | 2.9e-4 |
| JAX dot_product_attention (xla) | 2.8e-4 | 3.6e-4 | 3.6e-4 | 2.9e-4 |
| JAX plain_fp16 | 5.5e-4 | 7.2e-4 | 7.1e-4 | 5.5e-4 |
| plain C (fp32) | ~2e-7 | ~3e-7 | ~4e-7 | ~4e-7 |

## Timing method

- Warm-up, then enough back-to-back calls for about 1.5 s; one sync at the end. JAX dispatch is
  asynchronous, so at these call lengths (≥1 ms) dispatch is hidden.
- Order per shape is JAX, ours, ours, JAX (ABBA), and the two runs of each are averaged. The T4
  slows down when it hits its 70 W cap, so `nvidia-smi` logged the SM clock throughout.
- In every pair our kernel ran at a **lower** clock than JAX (for example ~500 vs ~1,100 MHz at
  T = 1024), because it keeps the tensor cores busier. The speed-ups below are not adjusted for that.
- "Forward + backward" = forward pass plus `jax.vjp` gradients for q, k, v (ours: forward,
  D = rowsum(dO·O), backward).

## Results (ms per call, same session, T4)

| T | forward JAX | forward ours | × | fwd+bwd JAX | fwd+bwd ours | × | fwd+bwd plain C (CPU) |
|---|---|---|---|---|---|---|---|
| 256 | 4.29 | 0.92 | 4.65 | 9.75 | 3.90 | 2.50 | 3,748 |
| 512 | 7.41 | 1.62 | 4.56 | 16.38 | 6.78 | 2.42 | 7,516 |
| 1024 | 13.66 | 3.13 | 4.37 | 29.89 | 12.55 | 2.38 | 15,740 |
| 2048 | 26.78 | 6.33 | 4.23 | 58.33 | 23.77 | 2.45 | 30,224 |
| 4096 | 50.19 | 10.36 | 4.85 | out of memory | 40.11 | – | skipped |

Our kernel reaches about 6–10 TFLOP/s of useful (causal) work at the throttled clock (7–10 forward, 6–9 forward + backward). Plain C
does 7–11 GFLOP/s on 4 CPU cores, about 1,000× slower than the T4 kernel.

**Backward only (ours, ms):**

| T | v2 (atomics) | best of v4/v5 (split) | faster by |
|---|---|---|---|
| 256 | 3.92 | 2.96 | 24% |
| 512 | 5.93 | 4.96 | 16% |
| 1024 | 10.28 | 9.27 | 10% |
| 2048 | 18.83 | 17.43 | 7% |
| 4096 | 36.07 | 30.15 | 16% |

An earlier session (same kernels except v4/v5) gave forward 3.6–4.5× and forward + backward
2.0–2.1× (v2 backward). Run-to-run differences come mostly from the GPU's clock and temperature.

## Limits

- One GPU model (T4), one head size (64), causal only, T a multiple of 64.
- JAX's fused attention paths (cuDNN, Pallas) were not available on this GPU.
- A JAX run on a Kaggle TPU was planned (`attn_jax_tpu_kaggle.ipynb`) but not run: Kaggle's TPU
  queue was full.
- Single-GPU only. At large scale the hard part is communication between chips, which this
  kernel does not address.

## Reproduce

On Kaggle: create a notebook, **File → Import notebook** → `attn_vs_jax_kaggle.ipynb`, set
**Accelerator → GPU T4 x2** with internet on, then **Run all** (about 7 GPU minutes). It writes
`attn_results.json`. To build the kernels locally:

```
nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC attn_bench.cu -o libattn.so
gcc -O3 -march=native -fopenmp -shared -fPIC attn_c.c -o libattn_c.so -lm
```

## Files

- `attn_bench.cu`: CUDA kernels (v1, v2, v4, v5) and the C API used from Python
- `attn_c.c`: plain C forward and backward
- `attn_vs_jax_kaggle.ipynb`: the T4 benchmark (correctness, timing, plain C)
- `attn_jax_tpu_kaggle.ipynb`: the TPU benchmark (not yet run)

Code written with the help of an AI assistant (Claude). MIT licence.
