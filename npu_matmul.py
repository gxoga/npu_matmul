"""npu_matmul - INT8 MatMul on Intel NPU / GPU

Execute INT8 matrix multiplication on Intel Lunar Lake / Meteor Lake
NPU (AI Boost) or integrated GPU, returning exact INT32 accumulated
results as FP32.

Features:
  - INT8 x INT8 -> INT32 internal accumulation -> FP32 output (exact via DMA bypass)
  - Multiple MatMul parallel branches in one compute graph (distributed across 6 NCE tiles)
  - Async pipelining via AsyncInferQueue

Example:
    from npu_matmul import NPUMatMul

    # Single MatMul
    mm = NPUMatMul(1024, 1024)
    C = mm.run(A_i8, B_i8)  # A(M,K) @ B(N,K)^T -> C(M,N) float32

    # Multiple parallel MatMuls
    mm = NPUMatMul(1024, 1024, num_parallel=7)
    results = mm.run_parallel([(A0,B0), (A1,B1), ..., (A6,B6)])

    # Async execution
    mm = NPUMatMul(1024, 1024, num_parallel=7, async_depth=4)
    results = mm.run_parallel(pairs)

License: MIT
"""
import os
import numpy as np
import openvino as ov
from openvino import opset13 as ops

__version__ = "0.1.0"

_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ov_cache")
os.makedirs(_CACHE, exist_ok=True)


class NPUMatMul:
    """INT8 MatMul engine on Intel NPU or GPU.

    Parameters
    ----------
    M : int
        Number of rows in output matrix (rows of A).
    K : int
        Inner dimension (columns of A = columns of B).
    N : int, optional
        Number of columns in output matrix (rows of B). Defaults to M (square output).
    num_parallel : int, default 1
        Number of independent MatMuls in one compute graph.
        Distributes work across 6 NCE tiles for higher utilization.
    async_depth : int, default 0
        AsyncInferQueue depth (nireq). 0 for synchronous execution.
        2-4 recommended for pipelining multiple inference requests.
    device : str, default "NPU"
        OpenVINO device name. "GPU" is also supported (accurate INT32, slower MatMul).

    Notes
    -----
    - Input: INT8 (numpy.int8), range [-128, 127].
    - Output: FP32 (numpy.float32), holding exact INT32 accumulated values.
    - Computes A @ B^T (B is transposed).
    - Uses convert(matmul, f32) -> output DMA path to bypass
      on-chip FP16 spill and preserve exact INT32 values.
    """

    def __init__(self, M, K, N=None, num_parallel=1, async_depth=0, device="NPU"):
        self.M = M
        self.K = K
        self.N = N if N is not None else M
        self.num_parallel = num_parallel
        self.async_depth = async_depth
        self.device = device

        self._core = ov.Core()
        self._build()

    def _build(self):
        """Build and compile the OpenVINO model."""
        params = []
        results = []
        for i in range(self.num_parallel):
            pA = ops.parameter([self.M, self.K], dtype=np.int8, name="A%d" % i)
            pB = ops.parameter([self.N, self.K], dtype=np.int8, name="B%d" % i)
            params.extend([pA, pB])
            cA = ops.convert(pA, ov.Type.i32)
            cB = ops.convert(pB, ov.Type.i32)
            mm = ops.matmul(cA, cB, False, True)  # A @ B^T, INT32 accumulation
            mm_f32 = ops.convert(mm, ov.Type.f32)  # FP32 output (DMA bypass, exact)
            results.append(ops.result(mm_f32, name="C%d" % i))

        model = ov.Model(results, params)

        config = {"CACHE_DIR": _CACHE}
        if self.async_depth > 0:
            config["PERFORMANCE_HINT"] = "THROUGHPUT"

        self._compiled = self._core.compile_model(model, self.device, config)
        self._infer = self._compiled.create_infer_request()

        if self.async_depth > 0:
            self._queue = ov.AsyncInferQueue(self._compiled, self.async_depth)
        else:
            self._queue = None

        # Warmup
        zA = np.zeros((self.M, self.K), dtype=np.int8)
        zB = np.zeros((self.N, self.K), dtype=np.int8)
        for i in range(self.num_parallel):
            self._infer.set_tensor("A%d" % i, ov.Tensor(zA))
            self._infer.set_tensor("B%d" % i, ov.Tensor(zB))
        self._infer.infer()

    def run(self, A, B):
        """Execute a single INT8 MatMul.

        Parameters
        ----------
        A : ndarray, shape (M, K), dtype int8
        B : ndarray, shape (N, K), dtype int8

        Returns
        -------
        C : ndarray, shape (M, N), dtype float32
            Result of A @ B^T. Holds exact INT32 accumulated values as FP32.
        """
        assert self.num_parallel == 1, "run() requires num_parallel=1. Use run_parallel() instead."
        self._infer.set_tensor("A0", ov.Tensor(np.ascontiguousarray(A)))
        self._infer.set_tensor("B0", ov.Tensor(np.ascontiguousarray(B)))
        self._infer.infer()
        return np.ascontiguousarray(
            self._infer.get_output_tensor(0).data
        ).view(np.float32).reshape(self.M, self.N).copy()

    def run_parallel(self, pairs):
        """Execute multiple independent INT8 MatMuls in parallel.

        Parameters
        ----------
        pairs : list of (A, B) tuples
            Each pair is (ndarray[M,K], ndarray[N,K]) of INT8 matrices.
            len(pairs) <= num_parallel.

        Returns
        -------
        results : list of ndarray, each shape (M, N), dtype float32
        """
        assert len(pairs) <= self.num_parallel

        if self._queue is not None and self.async_depth > 0:
            return self._run_async(pairs)
        else:
            return self._run_sync(pairs)

    def _run_sync(self, pairs):
        for i, (A, B) in enumerate(pairs):
            self._infer.set_tensor("A%d" % i, ov.Tensor(np.ascontiguousarray(A)))
            self._infer.set_tensor("B%d" % i, ov.Tensor(np.ascontiguousarray(B)))
        self._infer.infer()
        results = []
        for i in range(len(pairs)):
            c = np.ascontiguousarray(self._infer.get_output_tensor(i).data)
            results.append(c.view(np.float32).reshape(self.M, self.N).copy())
        return results

    def _run_async(self, pairs):
        # Feed data into AsyncInferQueue for pipelined execution
        data = {}
        for i, (A, B) in enumerate(pairs):
            data["A%d" % i] = np.ascontiguousarray(A)
            data["B%d" % i] = np.ascontiguousarray(B)

        # Inject multiple requests to fill the NPU pipeline
        for _ in range(self.async_depth):
            self._queue.start_async(data)
        self._queue.wait_all()

        # Retrieve results from the last completed request
        infer_req = self._queue[self.async_depth - 1]
        results = []
        for i in range(len(pairs)):
            c = np.ascontiguousarray(infer_req.get_output_tensor(i).data)
            results.append(c.view(np.float32).reshape(self.M, self.N).copy())
        return results

    @property
    def device_name(self):
        """Full device name string."""
        return self._core.get_property(self.device, "FULL_DEVICE_NAME")

    @property
    def tops(self):
        """Peak INT8 performance in TOPS reported by the device."""
        gops = self._core.get_property(self.device, "DEVICE_GOPS")
        return gops.get(ov.Type.i8, 0) / 1000


if __name__ == "__main__":
    import time

    print("=== NPUMatMul Demo ===")

    size = 1024

    # Single MatMul
    mm = NPUMatMul(size, size)
    print("Device:", mm.device_name)
    print("INT8 TOPS:", mm.tops)

    A = np.random.randint(-100, 100, (size, size)).astype(np.int8)
    B = np.random.randint(-100, 100, (size, size)).astype(np.int8)
    C = mm.run(A, B)

    ref = A.astype(np.int32) @ B.astype(np.int32).T
    print("Accuracy: max_err =", np.max(np.abs(C.astype(np.int32) - ref)))

    # 7-parallel MatMul (async)
    mm7 = NPUMatMul(size, size, num_parallel=7, async_depth=4)
    pairs = [(A, B)] * 7

    # Warmup
    mm7.run_parallel(pairs)

    LOOP = 20
    start = time.perf_counter()
    for _ in range(LOOP):
        mm7.run_parallel(pairs)
    t = (time.perf_counter() - start) / LOOP * 1000
    tops = (7 * 2 * size ** 3 / (t / 1000)) / 1e12
    print("7-parallel async: %.1f ms (%.2f TOPS)" % (t, tops))
