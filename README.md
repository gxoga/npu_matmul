# npu_matmul - INT8 MatMul on Intel NPU/GPU via OpenVINO

A lightweight Python library that executes INT8 matrix multiplication on Intel NPU (AI Boost) or integrated GPU (Intel Arc), returning exact INT32 accumulated results as FP32.

## Observations

The notes below are based on local experiments on Intel Core Ultra 7 258V (Lunar Lake) with OpenVINO. They describe observed behavior in this setup and should not be read as vendor-confirmed architectural documentation.

### NPU Behavior Observed In This Setup

1. **INT32 accumulation was observed.** In these tests, `max_err = 0` was observed when comparing NPU output against a CPU INT32 reference for INT8 matmul on matrices up to 2048x2048.
2. **`convert(matmul_result, f32) -> output` preserved exact values in these tests.** This path appeared to write directly to host memory via DMA and avoid the behavior seen with other output paths. In the same setup, i32 output, f64 output, or consuming the matmul result in later operations showed FP16-like rounding.
3. **FP16-like spill behavior appeared near the SRAM limit.** With `Gather(a) + Gather(b) -> add -> output`, tensors near and above roughly 256 KB showed rounding behavior consistent with FP16 conversion:
   - Block size 128x128 (tensor = 64 KB): `max_err = 0`
   - Block size 256x256 (tensor = 256 KB): `max_err = 100`
4. **A single-consumer matmul output was important in this setup.** When a matmul output had more than one consumer in the graph, the observed output no longer matched the exact INT32 reference. The configuration that consistently preserved exact output here was `convert(f32) -> output` as the only consumer.
5. **INT32 behavior was also observed on small element-wise workloads.** For models containing only element-wise operations and no matmul, outputs matched INT32 reference results while tensor sizes remained small enough to stay on-chip.
6. **The device reported FP32 GOPS = 0.** In this environment, `INFERENCE_PRECISION_HINT=f32` did not change the observed behavior, and no software-side setting tested here prevented FP16 lowering in the affected paths.

### GPU Comparison

In the same test setup, the integrated GPU (Intel Arc 140V) did not show the same limitations:
- INT32 accumulation matched the CPU reference at the tested tensor sizes
- INT32 element-wise operations (divide, mod, Gather) remained exact in the tested cases
- No SRAM-related FP16-like spill was observed

Measured INT8 matmul throughput on the GPU was lower than on the NPU in these runs (roughly 0.1-0.2 TOPS vs. 5-7 TOPS), so within this project the GPU was more practical for post-processing steps such as mod or CRT than for matmul itself.

### Performance

The following numbers were measured locally on Intel Core Ultra 7 258V (Lunar Lake):

| Configuration | Size 1024x1024 | Effective TOPS |
|---|---|---|
| NPU sync, 1 MatMul | 1.9 ms | 1.1 |
| NPU async (nireq=4), 1 MatMul | 0.6 ms | 3.7 |
| NPU 7 parallel, async | 2.3 ms total | 6.5 |
| NPU 28 parallel, async | 8.4 ms total | 7.2 |
| NPU depth=128 chain, async | 26.5 ms (128 MatMuls) | 10.4 |
| NPU depth=256 x 7 parallel, async | 362.9 ms (1792 MatMuls) | **10.6** |
| GPU sync, 7 MatMul | 99.6 ms | 0.15 |

In this workload, observed NPU throughput approached 10.5 TOPS (22.7% of the reported peak 46.7 TOPS). Two forms of parallelism were tested:

- **Width** (`num_parallel`): Independent matmuls are placed as parallel branches in one compute graph and distributed across 6 NCE tiles. In these runs, this reached about 7 TOPS and appeared to become limited by host IO bandwidth (~8.8 GB/s).
- **Depth** (chained MatMuls): Matmuls are chained so intermediate data stays on-chip longer and host IO is reduced. In these runs, this reached about 10.5 TOPS.

Note: In these chained-matmul tests, intermediate results showed FP16-like precision loss, while the final output remained exact through the FP32 output path. For workloads that require exact intermediate results, width parallelism is the safer option in this implementation.

**Important caveat:** These measurements come from a narrow workload: each compute graph consists only of INT8 matmul operations, without convolutions, activations, or other operators that the compiler might schedule differently across the 6 NCE tiles. The 10.5 TOPS figure reflects this workload pattern only and should not be read as a general utilization claim for the hardware.

## Installation

```bash
pip install openvino numpy
```

Requires Intel hardware with NPU (Lunar Lake / Meteor Lake) or integrated GPU.

## Usage

```python
from npu_matmul import NPUMatMul
import numpy as np

# Single MatMul on NPU
mm = NPUMatMul(M=1024, K=1024)
A = np.random.randint(-100, 100, (1024, 1024)).astype(np.int8)
B = np.random.randint(-100, 100, (1024, 1024)).astype(np.int8)
C = mm.run(A, B)  # C = A @ B^T, shape (1024, 1024), dtype float32
# max_err = 0 (exact INT32 values in FP32 container)

# 7 parallel MatMuls with async pipelining
mm7 = NPUMatMul(1024, 1024, num_parallel=7, async_depth=4)
pairs = [(A0, B0), (A1, B1), ..., (A6, B6)]
results = mm7.run_parallel(pairs)  # list of 7 float32 arrays

# Same API works on GPU
mm_gpu = NPUMatMul(1024, 1024, device="GPU")
C_gpu = mm_gpu.run(A, B)
```

## API

### `NPUMatMul(M, K, N=None, num_parallel=1, async_depth=0, device="NPU")`

| Parameter | Description |
|---|---|
| `M` | Number of rows in output (rows of A) |
| `K` | Inner dimension (columns of A = columns of B) |
| `N` | Number of columns in output (rows of B). Defaults to M. |
| `num_parallel` | Number of independent MatMuls in one model. Distributes across 6 NCE tiles. |
| `async_depth` | AsyncInferQueue depth (nireq). 0 = sync. 2-4 recommended. |
| `device` | `"NPU"` or `"GPU"` |

### Methods

- `run(A, B) -> ndarray[M,N] float32`: Single MatMul. Requires `num_parallel=1`.
- `run_parallel(pairs) -> list[ndarray]`: Multiple MatMuls. `pairs` is a list of `(A, B)` tuples.

### Properties

- `device_name`: Full device name string (for example, `"Intel(R) AI Boost"`)
- `tops`: Peak INT8 TOPS reported by the device

## How It Works

```text
Input (INT8)
    -> NPU DPU (MAC array): INT8 x INT8 -> INT32 accumulation
    -> NPU SHAVE (DSP): convert(INT32 -> FP32)
    -> DMA path to host memory
Host memory (FP32) -> exact INT32 value
```

The critical implementation detail is ensuring each MatMul node has exactly one consumer: `convert(f32) -> output`. Multiple consumers were associated with FP16-like precision loss in the tests above.

## Limitations

- Input must be INT8 (`numpy.int8`, range [-128, 127])
- Output is FP32 and is intended to hold exact INT32 accumulated values
- Computes `A @ B^T` (B is transposed). For `A @ B`, pass `B.T` as the second argument.
- Model compilation on first use takes several seconds (cached via OpenVINO `CACHE_DIR`)
- NPU memory limits may restrict very large `num_parallel` values at large matrix sizes

## License

MIT License. See LICENSE file.

Dependencies: OpenVINO (Apache-2.0), NumPy (BSD-3-Clause).
