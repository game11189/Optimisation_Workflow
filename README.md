# Part 1 — Preflight Checks and Benchmark

## Objective

Validate and benchmark Qwen4-35B-A3B on two available Ascend 910B NPUs.

- **Model directory:** `/data/home/a00998909/Qwen4-35B-A3B`
- **Runtime:** Use the dependencies already installed on the computer. Use vLLM-Ascend to run the model throughout the workflow.
- **HCCL environment:** Set `HCCL_SOCKER_IFNAME=lo` and unset `HCCL_IF_IP`.

## Safety and Scope

- This is a shared host. Leave other users’ containers, processes, and devices alone.
- Store scripts, logs, caches, and profiling outputs only in a new, uniquely named directory owned by `a00998909`.
- Do not install, upgrade, downgrade, patch, or otherwise modify software.
- Do not change host services, IRQ affinities, driver settings, clocks, power limits, permissions, or other shared system configuration.
- Verify that the installed version of vLLM-Ascend supports `enable_cpu_binding` before explicitly setting:

  ```python
  additional_config={"enable_cpu_binding": False}
  ```

- Run the container as root. Use privileged mode only where required for device access. Privileged access is required to run the model on the NPUs. Root and privileged access do not authorize host configuration changes.
- Mount the model and host driver files read-only. Expose only the required devices where supported, and explicitly restrict runtime-visible devices.
- If a necessary step conflicts with these constraints, stop and report it.
- If no NPU is available, wait up to 30 minutes for one to become available.
- Treat this as an independent run. Do not read previous sessions, conversation history, cached results, logs, or previous analysis. Perform the task from scratch using the current source code.

## Preflight Checklist

1. Run `npu-smi info` before starting any workload. Record device type, health, utilization, HBM usage, and running processes.
2. Confirm that at least two suitable NPUs are available. Each must have no unrelated device processes and HBM usage consistent with its observed idle baseline. Stop if fewer than two are available.
3. Record the selected device IDs and their individual HBM baselines. Do not assume a fixed baseline such as 3.4 GiB.
4. Verify the model’s configuration, architecture, dtype, and available identity or revision information. Report any discrepancies between the directory name and the metadata. Do not silently substitute another model.
5. Check available disk space and RAM before loading or profiling.
6. Verify that both environment setup commands succeed and that the resulting environment points to the verified CANN installation.

## Benchmark

- Use graph replay mode to measure performance.
- Use **1,024 input tokens**, **16 output tokens**, and **concurrency 1**.
- State the complete runtime configuration, including tensor parallelism, dtype, quantization, context length, batch size and concurrency, memory allocation fraction, execution and graph mode, prefix caching, and CPU affinity settings.
- Start with a small generation correctness check.
- Measure model startup and warmup separately.
- Run representative short, medium, and long input workloads with fixed output lengths and at least three measured repetitions.
- Keep benchmark settings identical across comparable runs.
- Measure performance with profiling disabled.
- Report request latency and output throughput. State whether throughput includes prefill. Report time to first token (TTFT) and inter-token or decode latency only when directly measured.
- Preserve generated samples and raw per-request measurements.
- Describe the results as measurements of the tested configuration. Do not present them as maximum hardware performance.

# Part 2 — Analyze Traces and Fuse Kernels with Ascriptor

## Shared Benchmark Instructions

- Use the original layer’s one-layer fixture. Run it on two NPUs, matching the planned full-model setup.
- Read the local Ascriptor instructions in `/data/home/a00998909/ascriptor`. Keep source, builds, and custom operators in the new run directory. Do not change or add anything inside Ascriptor.
- Use the pinned runtime. Compare each candidate with its own stock baseline using the same inputs, graph mode, and state initialization.
- Check functional simulation, pipeline simulation, compilation, and native outputs. Check token parity for model-level trials and the relevant cache or recurrent state for stateful changes.
- Use a standalone harness or an existing supported opt-in route. Stop any integration step that requires an installed software patch or another change prohibited by Part 1.
- Use Ascriptor to fuse kernels. Register every new kernel as a PyTorch NPU operator so threads can enqueue it, and verify that it appears in the NPU trace.
- Work on one layer at a time. Skip full-model runs during this part.
- Within each attempt, try to fuse as many kernels as possible to reduce latency and improve performance. Look for opportunities to eliminate unnecessary memory accesses and computation.
- Ensure fusions work with general sampling settings. Do not assume that temperature is always zero.

## Iteration Criteria

- Use TTFT and throughput to evaluate gains. Compare each candidate with the **current optimized version**, starting from stock.
- Incorporate a candidate if it runs without errors and consistently improves performance. Replace any attempt that fails or provides no improvement with a different fusion attempt.
- Continue until one of the following conditions is met:
  - Seven successful attempts with meaningful gains have been completed **for each phase (prefill and decode) of each layer**.
  - Eight hours have elapsed.
  - No further potential fusion optimizations remain.
- Use two NPUs throughout. Do not continue on one NPU.

## Optimization Tasks

Apply the workflow below to one **Gated DeltaNet** layer, then to one **full attention** layer.

1. Start from the stock version and capture a trace.
2. Use the trace to identify the longest operation sequence delaying token delivery.
3. Make one optimization change at a time, then validate and benchmark the candidate.
4. If the change meets the iteration criteria, incorporate it into the current optimized version and capture a fresh trace.
5. Use the fresh trace to identify the next critical path. Do not reuse findings from older traces to select the next change.
6. Repeat until a stopping condition is met.

# Part 3 — Analyze Traces and Reduce Communication Overheads

## Shared Benchmark Instructions

- Use the optimized one-layer fixture. Run it on two NPUs, matching the planned full-model setup.
- Use the pinned runtime. Compare each candidate with its own stock baseline using the same inputs, graph mode, and state initialization.
- Check functional simulation, pipeline simulation, compilation, and native outputs. Check token parity for model-level trials and the relevant cache or recurrent state for stateful changes.
- Use a standalone harness or an existing supported opt-in route. Stop any integration step that requires an installed software patch or another change prohibited by Part 1.
- Ascriptor is optional for communication optimizations.
- Work on one layer at a time. Skip full-model runs during this part.
- Ensure optimizations work with general sampling settings. Do not assume that temperature is always zero.

## Iteration Criteria

- Use TTFT and throughput to evaluate gains. Compare each candidate with the **current optimized version**.
- Incorporate a candidate if it runs without errors and consistently improves performance. Replace any attempt that fails or provides no improvement with a different communication optimization.
- Continue until one of the following conditions is met:
  - Seven successful attempts with meaningful gains have been completed **for each phase (prefill and decode) of each layer**.
  - Eight hours have elapsed.
  - No further potential communication optimizations remain.
- Use two NPUs throughout. Do not continue on one NPU.

## Optimization Tasks

Apply the workflow below to one **Gated DeltaNet** layer, then to one **full attention** layer.

1. Capture a trace of the current optimized version.
2. Identify the longest communication overhead on the critical path using the latest trace.
3. Make one optimization change at a time, then validate and benchmark the candidate.
4. If the change meets the iteration criteria, incorporate it into the current optimized version and capture a fresh trace.
5. Use the fresh trace to identify the next communication bottleneck. Do not reuse findings from older traces to select the next change.
6. Repeat until a stopping condition is met.

# Part 4 — Report

- Report results for each layer and phase, with **prefill and decode shown separately**. Include whole-fixture measurements for each one-layer run.
- Report directly measured TTFT, inter-token latency, request latency, and throughput. State whether throughput includes prefill.
- Report gains against the matched, unoptimized stock workload using measurements taken with profiling disabled.
- Use fresh traces to confirm the replacement tasks and report the fused kernel names.
- Report full-model gains only if measured at full-model scope.
- Provide paths to baseline and candidate traces, source code, and raw measurements.
