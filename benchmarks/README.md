# Benchmarks

> [!WARNING]
> **Heavily vibe-coded & fast-moving:** These benchmark scripts and harnesses are vibe-coded right alongside the engine and updated frequently as new features land. Expect CLI flags, defaults, and measured numbers to shift — and expect temporary regressions across fast-moving pushes on `main`.

All benchmarks run directly against the patched ExLlamaV3 engine. Set `EXL3_MODEL_DIR` or pass `--model-dir /path/to/model`.

```bash
export EXL3_MODEL_DIR=/path/to/Qwen4-35B-A3B-EXL3
```

## 1. Core Single-Stream Prefill & Decode Speed

```bash
EXL3_QSA_COMPACT_RAW_K=1 EXL3_QSA_SHARED_SINGLE_SEQ=1 \
  python3 benchmarks/bench_exl3_speed.py --model-dir "$EXL3_MODEL_DIR" \
  --ctx 24576 --kv 4 --mtp 4 --lengths 4096 16384
```

## 2. Sustained Multi-Stream Concurrency (Resident 49K Q4)

```bash
EXL3_ROCM_DECODE_MAX_BSZ=16 EXL3_QSA_COMPACT_RAW_K=1 \
  python3 benchmarks/bench_sustained_swarm.py --model-dir "$EXL3_MODEL_DIR" \
  --ctx 49152 --kv 4 --mtp 4 --draft-max-rows 16 --gdn-single-fence
```

## 3. Adaptive MoE Offload: Parity Sweep (Gate 1) & 320K/512K Unlock (Gate 2)

```bash
# Gate 1: Bit-exact greedy SHA-256 parity + real VRAM reclaim across policies
EXL3_MOE_OFFLOAD=1 python3 benchmarks/bench_moe_offload.py \
  --mode parity-sweep --model-dir "$EXL3_MODEL_DIR" \
  --policies static_pin,hybrid_pin_lru,adaptive_predictive,lru \
  --budgets 8.0,7.0 --mtps 0,4

# Gate 2: 320K Q4 and 512K Q2 populated context with 90%-depth needle retrieval
EXL3_MOE_OFFLOAD=1 EXL3_QSA_COMPACT_RAW_K=1 python3 benchmarks/bench_moe_offload.py \
  --mode context-unlock --model-dir "$EXL3_MODEL_DIR" \
  --policy hybrid_pin_lru --budget 7.5 --ctx-configs 327680:4:4,524288:2:4
```

## 4. Six-Slot 448K Q2 Swarm Concurrency & Populated Contexts

```bash
EXL3_MOE_OFFLOAD=1 EXL3_ROCM_DECODE_MAX_BSZ=16 EXL3_QSA_COMPACT_RAW_K=1 \
  EXL3_QSA_SHARED_SINGLE_SEQ=1 \
  python3 benchmarks/bench_swarm_concurrency.py \
  --model-dir "$EXL3_MODEL_DIR" \
  --ctx 458752 --kv 2 --slots 6 --mtp 4 --draft-max-rows 16 \
  --policy hybrid_pin_lru --budget 6.75 \
  --pool-slots 1536 --per-layer-reserved 34 \
  --suites scaling,mtp_ab,contexts
```

## 5. Isolated Microbenchmarks & Correctness Gates

- **ROCm Zero-Copy vs SDMA & Event-Handoff Microbenchmark (no model weights required):**
  `python3 benchmarks/microbench_moe_handoff_rocm.py`
- **Swarm6 RAM-Tier (`CPUPageCache`) `8 × 64K` Overflow & Async GDN Restoration:**
  `EXL3_MOE_OFFLOAD=1 EXL3_GDN_ASYNC_FENCE=1 python3 benchmarks/bench_swarm6_ram_tier.py --model-dir "$EXL3_MODEL_DIR" --sessions 8 --prompt-len 65536`
- **Adaptive Capacity, Warm-Priority Scheduling & Heterogeneous Growth (live server):**
  `python3 benchmarks/bench_adaptive_capacity.py --mode scaling` (also supports `--mode unequal-growing` and `--mode cold-storm`)
- **12-Agent Steady-State (6 VRAM-Resident vs 12 RAM-Switching, live server):**
  `python3 benchmarks/bench_12_agent_steady_state.py`
- **12-Agent Parallel Tool-Call Swarm with RAM Switching (live server):**
  `python3 benchmarks/bench_12_agent_swarm.py`
- **Patch `0013` Hardware SDMA Layer-Ahead Prefill Prefetch Flags:**
  `EXL3_MOE_PREFILL_PREFETCH=1 EXL3_MOE_PREFILL_SDMA=1 EXL3_MOE_PREFILL_PREFETCH_WRAP=1 EXL3_MOE_FUSED_ROWS=2048` paired with `--chunk 2048` (e.g., on `bench_swarm_concurrency.py` or server launches).
- **QSA Compact Ring Bit-Exact Plane Check:**
  `python3 benchmarks/check_qsa_ring_planes.py`
- **PCIe H2D Expert Transfer Microbenchmark (no model weights required):**
  `python3 benchmarks/bench_pcie_expert_transfer.py`
- **Cycle 4 Fused Shared-MLP + R=16 A/B:**
  `python3 benchmarks/microbench_cycle4_ab.py --model-dir "$EXL3_MODEL_DIR"`
- **Cycle 5 MoE Prefill H2 Concurrency + Sliced GEMV A/B:**
  `python3 benchmarks/microbench_cycle5_ab.py --model-dir "$EXL3_MODEL_DIR"`
- **RAM-First & Budgeted Disk Cache Restoration:**
  `python3 benchmarks/bench_agent_cache.py --help`

Reference RX 9070 XT verified results are recorded in [results/rx9070xt_verified.json](results/rx9070xt_verified.json) and summarized in [docs/benchmarking.md](../docs/benchmarking.md).
