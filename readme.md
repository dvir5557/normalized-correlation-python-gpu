# A Progressive Lab Manual in GPU Acceleration with CuPy

This document transforms the high-level design specification into an actionable, executable lab manual. Follow the specifications, data structures, and mathematical definitions below to implement each stage of the pipeline.

---

## Global Environment & Architectural Setup

To ensure consistency across all implementations and validation stages, use the following standardized dimensions, configurations, and baseline mathematical definitions.

### 1. Unified Execution Parameters
Every stage must use these exact parameters for its data matrices to ensure performance benchmarks and memory allocation footprints are comparable:

**Buffer Size (N_samples):** 1024 samples
**Template Size (N_template):** 128 samples
**Number of Unique Templates (M):** 4 templates
**Batch Size (B):** 64 buffers processed simultaneously per execution cycle
**Configurable Expected Peak Spacing (peak_spacing):** Default to 240 samples. This must be passed as a variable or argument to the grid-search logic, never hard-coded as a literal value.
**Detection Threshold (tau):** A configurable float between 0.0 and 1.0 (e.g., 0.65).

### 2. Mathematical Definition: Normalized Cross-Correlation (NCC)
For an incoming buffer x of length N_samples and a template t of length N_template, the Normalized Cross-Correlation vector R is defined at each shift window n as:

R[n] = Sum(x[n+m] * t[m]) / Sqrt(Sum(x[n+m]^2) * Sum(t[m]^2))

---

## Section 0 — Baseline Implementation and Measurement Harness

### Objective
Create a verifiably correct CPU gold standard and a naive GPU port. Establish an accurate performance measurement infrastructure utilizing asynchronous CUDA events.

### Exercise Tasks
1. **Synthetic Data Generation:** Generate a synthetic input tensor of shape (B, N_samples) containing white Gaussian noise interspersed with randomized, attenuated insertions of your M templates (shape (M, N_template)).
2. **NumPy Oracle:** Write a pure CPU baseline function using NumPy or SciPy (`scipy.signal.correlate` with `mode='valid'`). 
   * Iterate over the batch dimension B and template dimension M using native host loops.
   * Extract peak positions where R[n] > tau.
   * Implement a host-side grid-search function: scan the extracted peaks; if no peak is detected within an interval of `peak_spacing`, inject a synthetic peak at the expected sample index.
3. **Naive CuPy Port:** Copy your loop logic exactly, substituting `np` with `cp`. Maintain the nested loops over B and M on the host, sending array slices to the GPU one by one.
4. **CUDA Event Timing:** Implement a benchmarking loop that runs both versions for 20 iterations. **Discard the first iteration (warmup)** to eliminate cold JIT compilation times. Time the GPU execution exclusively using `cupy.cuda.Event` recording and synchronization.
5. **Validation:** Assert that the extracted peak indices from your CuPy port match your NumPy oracle exactly. Plot a baseline curve of **Throughput (Buffers/Sec) vs. Threshold (tau)**.

---

## Section 1 — Streams and Introduction to Profiling

### Objective
Integrate basic concurrent execution structures and insert telemetry markers to analyze host-device execution gaps via NVIDIA Nsight Systems.

### Exercise Tasks
1. **NVTX Range Annotation:** Import `cupy.cuda.nvtx` and wrap each phase of your loop—Host-to-Device (H2D) transfer, Compute/Correlation, Peak Detection, and Device-to-Host (D2H) transfer—in explicit NVTX ranges. Ensure you use string wrappers carefully:
   ```python
   # Example pattern
   # with cp.cuda.nvtx.Range("H2D_Transfer"):
   #     pass
   ```
2. **Stream Instantiation:** Create a non-default CUDA stream object using `stream = cp.cuda.Stream(non_blocking=True)`.
3. **Stream Dispatch:** Execute your data transfers and CuPy array operations within this stream context manager (`with stream:`).
4. **Profiling Execution:** Profile your script using Nsight Systems (`nsys profile python section1.py`). Open the resulting timeline in Nsight Systems and inspect the stream row. Note how the timeline remains serialized (no overlap between compute and transfers) despite using a custom stream. Write a brief comment in your script explaining why pageable host memory causes this serialization.

---

## Section 2 — Pinned Memory

### Objective
Eliminate OS-staged memory copy overhead by utilizing page-locked host memory allocations, creating the prerequisite environment for genuine asynchronous execution.

### Exercise Tasks
1. **Pre-allocated Pinned Buffers:** Stop using standard NumPy memory allocations for your host-side streaming data. Instead, allocate a fixed ring of reusable host transfer buffers using CuPy’s pinned memory allocator:
   ```python
   # pinned_mem = cp.cuda.alloc_pinned_memory(size_in_bytes)
   ```
2. **Size Optimization:** Size this pinned memory area to match the exact requirements of your multi-template batch workload (B x M x samples).
3. **Asynchronous Transfer Modification:** Modify your data transfer invocations to utilize non-blocking asynchronous copies using the designated stream keywords.

---

## Section 3 — Overlapping Transfer with Compute

### Objective
Design and implement a multi-stream pipelined architecture that achieves true concurrent execution of communication and computation workloads on the GPU.

```
Stream 1:  [ H2D Chunk 1 ] [ Compute Chunk 1 ] [ D2H Chunk 1 ]
Stream 2:                 [ H2D Chunk 2 ]     [ Compute Chunk 2 ] [ D2H Chunk 2 ]
```

### Exercise Tasks
1. **Chunk Partitioning:** Divide your overall batch B=64 into four separate execution chunks of size B_chunk=16.
2. **Multi-Stream Pool:** Instantiate an array of 4 distinct `cupy.cuda.Stream` objects.
3. **Pipeline Implementation:** Implement a double-buffered or multi-stream pipelined execution loop. For chunk index i, orchestrate operations across your stream pool such that while `Stream[i]` is executing the correlation kernel on chunk i, `Stream[i+1]` is simultaneously performing the H2D transfer of chunk i+1.
4. **Cross-Stream Synchronization:** Utilize `cupy.cuda.Event` objects to pass completion dependencies between streams where memory dependencies overlap.
5. **Profiler Verification:** Profile this stage in Nsight Systems. Verify that the hardware copy engines (H2D and D2H) show active blocks overlapping in time with your execution grid rows.

---

## Supplementary Section A — Device-Side Thresholding and Compaction

### Objective
Shift data processing burdens from the CPU to the GPU by replacing large tensor copies with device-side boolean evaluation and index stream compaction.

### Exercise Tasks
1. **Boolean Masking:** Write a CuPy operation that evaluates the output correlation tensor directly on the device, producing a boolean mask where R[n] > tau.
2. **Index Extraction:** Use `cupy.nonzero()` or `cupy.where()` to extract the exact linear indices of the elements that passed the threshold.
3. **Coordinate Preservation Matrix:** Map these flattened indices back to their original coordinates, preserving an explicit relationship showing exactly which **Batch ID** and **Template ID** generated each peak.
4. **Compacted D2H Transfer:** Transfer *only* this compacted list of indices and coordinates back to host memory, bypassing the need to transfer the massive uncompacted correlation tensor.
5. **Metric Evaluation:** Run benchmarks across various threshold parameters (tau from 0.1 to 0.95). Prove that as tau increases, your total pipeline throughput increases due to reduced D2H PCIe traffic and lower host grid-search workloads.

---

## Supplementary Section B — Kernel Fusion as an Intermediate Step

### Objective
Reduce global-memory traffic and register pressure by fusing post-correlation elementwise operations before progressing to low-level FFT customizations.

### Exercise Tasks
1. **Identify Candidates:** Locate the consecutive elementwise operations following your correlation step (e.g., matching shapes, squaring values, applying scales, tracking denominators).
2. **Implement CuPy Fusion:** Wrap these operations into a single function and decorate it with `@cupy.fuse()`.
3. **Kernel Comparison:** Compare the execution profile of the fused implementation against the unfused baseline. Use Nsight Systems to confirm that the number of independent kernel launches drops and memory throughput becomes more efficient.

---

## Section 4 — Asynchronous Peak Detection via Host Callback

### Objective
Decouple device execution from host main-thread execution by scheduling non-blocking CPU processing tasks within the GPU stream.

### Exercise Tasks
1. **Define the Host Callback Function:** Write a native Python function to handle the grid-search logic on your extracted, compacted peak data. 
   * **Constraint:** You must not call any CUDA API operations inside this function. It must process only data that has completely arrived in host memory.
2. **Enqueue via Stream Callback:** Schedule the execution of your grid-search function using CuPy’s stream callback interface.
3. **Non-Blocking Validation:** Add a telemetry trace statement right after the callback registration in your main script. Verify that the main CPU thread passes this line and continues executing long before the callback function completes its workload.

---

## Section 5 — A Custom Correlation Using cuFFT and cuFFT Callbacks

### Objective
Replace the high-level correlation library calls with manual, low-level real-to-complex (R2C) cuFFT plans, using store callbacks to fuse frequency-domain conjugate multiplications directly into the transform.

### Exercise Tasks
1. **Environment Constraint Verification:** Add an assertion block at the entry point of your script that checks your runtime configuration. Read `cupy.cuda.cufft` attributes to confirm JIT callback or static library capability, raising an explicit `RuntimeError` if the environment lacks a full CUDA Toolkit compiler toolchain or uses incompatible dynamic linkages.
2. **Forward Plan Design:** Construct a 1D Real-to-Complex (R2C) cuFFT execution plan spanning your contiguous sample axes. Ensure your array layouts allocation matches (B, M, N_samples).
3. **Frequency Domain Conjugate Fusion Kernel:** Write a custom CUDA C kernel defining a cuFFT Store Callback. This callback must intercept output elements from the forward transform step and multiply them by the complex conjugate of your pre-computed template frequency spectrum before writing the results to global memory.
4. **Denominator Normalization Engine:** Implement a separate box-filter or cumulative sum running on the device to compute local energy windows, producing the mathematical denominator defined in the baseline parameters.
5. **Inverse Plan Execution:** Execute a Complex-to-Real (C2R) inverse cuFFT plan to transform the fused product tensor back to the time domain, yielding the completed NCC matrix numerator.

---

## Section 6 — Reduced Precision (float16)

### Objective
Incorporate mixed-precision computing by designing a half-precision 1D FFT execution pipeline using the low-level `XtPlanNd` cuFFT interface to overcome the lack of native `complex32` datatypes.

### Exercise Tasks
1. **Interleaved Real-Imaginary Structure:** Allocate real `float16` scratch arrays of dimension (B, M, 2 x N_samples) to store interleaved real and imaginary components.
2. **XtPlanNd Instantiation:** Initialize a low-level cuFFT execution context using `cupy.cuda.cufft.XtPlanNd`, explicitly passing the half-precision data type token `CUDA_C_16F` or its underlying equivalent.
3. **Custom Half-Precision Multiplication Kernel:** Write a custom CuPy Elementwise or Raw Kernel that processes your interleaved `float16` pairs. Implement the complex multiplication by hand.
   * **Precision Constraint:** Accumulate your internal cross-term additions using `float32` registers to protect against underflow/overflow, then cast and write the final result back out to your `float16` destination buffer.
4. **Accuracy/Throughput Trade-off Evaluation:** Graph two concurrent performance curves against the threshold parameter: **Throughput (Buffers/Sec)** and **Missed-Peak Rate**. Compare these curves directly to your Section 0 single-precision baseline to quantify the exact numerical precision penalty.

---

## Section 7 — Capturing the Pipeline into a CUDA Graph

### Objective
Eliminate driver-side CPU launch latencies by wrapping your static-shape GPU pipeline stages into an executable CUDA Graph.

### Exercise Tasks
1. **Isolate the Static Front-End:** Separate your pipeline code into two zones: a static-shape execution zone (H2D transfer, FFT, callback multiplication, IFFT, and threshold evaluation) and a dynamic data-dependent execution zone (index compaction and host peak detection processing).
2. **Graph Capture Routine:** Instantiate a `cupy.cuda.Graph()` object. Begin capturing stream operations, trigger your static pipeline components sequentially, and then close the capture block.
3. **Execution Loop Modification:** Replace your legacy kernel launch sequences in the main benchmark section with a single call to launch the graph.
4. **Performance Evaluation:** Measure and record your overall processing throughput. Quantify the exact overhead reduction achieved by shifting from individual kernel launches to graph-level execution.

---

## Section 8 — Compiler Fast-Math and Final Micro-Optimizations

### Objective
Maximize execution speed by tuning your custom kernels with low-level compilation options, and define acceptable error tolerances for the optimized code.

### Exercise Tasks
1. **Compiler Optimization Flags:** Modify your custom RawKernel initialization options by passing the fast-math optimization arguments.
2. **Launch Bounds Enforcement:** Annotate your custom kernel entry functions with explicit hardware constraints: `__global__ void __launch_bounds__(BLOCK_SIZE, 2) kernel_name(...)`.
3. **Profile Telemetries:** Compile using line-information generation toggles (`-lineinfo`). Use Nsight Compute to evaluate register utilization and check for resource stalls.
4. **Tolerances Definition:** Due to optimization liberties taken by `-ffast-math`, your output values will begin to diverge from the Section 0 NumPy oracle. Implement a numerical validation metric using `cupy.allclose` and define an acceptable floating-point divergence tolerance.

---

## Bonus Section — Stream Callbacks and CUDA Graph Capture Compatibility Lab

### Objective
Diagnose and resolve stream capture failures that happen when combining stream callbacks with CUDA Graph captures.

### Exercise Tasks
1. **Reproduce Capture Failure:** Take your working implementation from Section 4 (which uses `Stream.add_callback`) and attempt to wrap it in a graph capture block. Run the script, observe the resulting CUDA driver exception or graph capture failure, and locate the line where the capture is invalidated.
2. **Refactor to Partial Capture:** Resolve the failure by decoupling the graph from the callback. Modify your architecture so that the graph captures only the static GPU pipeline operations up to the threshold evaluation. Keep the host callback registration and the data-dependent grid search outside the graph capture zone, launching them directly on the stream after the graph executes.
3. **Verify Pipeline:** Run the updated implementation to confirm that it executes without errors, combining the benefits of a low-overhead GPU graph front-end with asynchronous CPU peak processing.