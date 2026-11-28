# Open PRs: what each needs — and the perf chase plan

Status: **the chase is complete.** M0-M5 (#75 pin; #80 as `0012`; #81 as `0013`-`0015`; #83 as `0016`; #86 as
`0017`; #61 as `0018`, opt-in) are ported and **measured on the pair** — legs `tf137-m1`, `tf137-m2`,
`tf137-m3-off`, `tf137-m3`, `tf137-m4`, `tf137-m5-off`, `tf137-m5`. Final: prefill +30.9% (6.2K) and +31.1%
(25K) over the pre-chase base (1305/1301 -> 1708/1706 tok/s), 25K TTFT 85.2 -> 65.0 s, and the greedy
`token_sha` contract unchanged through all seven measured legs. `PROMPT_WIDE` ships default **1** (flipped
2026-11-28 after the A/B; the on-leg is the measured-better configuration; `PROMPT_WIDE=0` opts out).
Base: `tf137-recipe-port` (TensorFold `b3366549` + 18 patches),
pair baseline in `docs/tf137-port.md` ("GPU check on the pair"): prefill ~1305 tok/s, decode 41 /
70-75 / 89-90 tok/s at 1/4/8 streams, both legs clock-capped at 2200 MHz.

## Measured on the pair

The `tf137-m1` leg (2026-11-28) is the first chase leg: 12 patches + the M0 pin landed together (one rebuild),
same `.env` (`PARALLEL=8 HEAD=q8 MEMORY_RESERVE_GIB=6.5 L2PF=1 MAX_TOKENS=65536`), same 2200 MHz cap, same
`scripts/bench.py` prompts as the `tf137` leg. Medians of 3:

| Metric (median of 3) | tf137 leg (11 patches, no pin) | tf137-m1 leg (12 patches + pin) | Δ |
| --- | ---: | ---: | ---: |
| Prefill 6.2K words, tok/s | 1305 | 1404 | **+7.6%** |
| Prefill 25K words, tok/s | 1301 | 1412 | **+8.5%** |
| Decode 1 stream, total tok/s | 41.2 | 40.2 | parity (trial noise; trial 2 reads 42.7 vs 42.3) |
| Decode 4 streams, total tok/s | 70.9 | 72.5 | +2.3% |
| Decode 8 streams, total tok/s | 89.5 | 91.0 | +1.7% |
| Greedy contract `token_sha` | `be6b87b2465d` / `ee8bd091ff17` / `46670d94e046` | identical | unchanged |

Reading:

- The contract hashes are byte-identical, which is what patch `0012`'s bit-identical-arithmetic claim demands —
  the gain is real work speedup, not different math.
- Prefill's +7.6-8.5% exceeds #80's claimed +6.7%; decode's +1.7-2.3% matches the claimed +1.6-1.9%. The leg
  cannot split M0 from M1 (they landed in one rebuild), but pr-75 measured the pin alone as throughput-neutral,
  so the prefill gain is attributed to #80 first; the pin's contribution would be sustained-clock behaviour,
  not a kernel speedup. The user also reports CPU temperatures down after the pin — pr-75's predicted effect
  (hottest `acpitz` 94 C peaks -> 74 C steady on their pair).
- 6.2K-word prefill now reads 1404-1433 across trials and 25K reads 1407-1412: tight, cold (cached=0), TTFT
  down ~1.4 s at 6.2K (21.0 -> 19.6 s) and ~6.7 s at 25K (85.2 -> 78.5 s) against the tf137 leg.

The `tf137-m2` leg (2026-11-28) adds patches `0013`-`0015` (#81, the fused prompt-chunk kernel) on the same
`.env` and cap. Medians of 3 against the `tf137-m1` leg:

| Metric (median of 3) | tf137-m1 (12 patches) | tf137-m2 (15 patches) | Δ | vs pre-chase base |
| --- | ---: | ---: | ---: | ---: |
| Prefill 6.2K words, tok/s | 1404 | 1454 | **+3.6%** | **+11.4%** |
| Prefill 25K words, tok/s | 1412 | 1460 | **+3.4%** | **+12.2%** |
| Decode 1 stream, total tok/s | 40.2 | 41.0 | parity (noise) | parity |
| Decode 4 streams, total tok/s | 72.5 | 72.9 | parity | +2.7% |
| Decode 8 streams, total tok/s | 91.0 | 90.2 | parity | +1.7% |
| Greedy contract `token_sha` | identical to tf137 | identical | unchanged | unchanged |

Reading:

- Prefill's +3.4-3.6% lands at the top of #81's claimed +2.0-3.2%. The gain is uniform across prompt sizes —
  expected, since the `fuses()` gate (rows > partials capacity / nch) fires on every prompt-chunk-sized sparse
  call, not only the huge ones.
- Decode is parity everywhere, as expected for a prefill-only kernel. TTFT 25K down another ~2.2 s
  (78.5 -> 76.2 s).
- The three contract hashes are unchanged for the third consecutive leg.

The `tf137-m3` legs (2026-11-28) add patch `0016` (#83, the absorb-MMA GEMMs) and run the gate both ways, same
`.env` and cap. Medians of 3:

| Metric (median of 3) | tf137-m2 (15 patches) | tf137-m3-off (`ABSORB_MMA=0`) | tf137-m3-on (`ABSORB_MMA=1`, the default) |
| --- | ---: | ---: | ---: |
| Prefill 6.2K words, tok/s | 1454 | 1466 | **1611** |
| Prefill 25K words, tok/s | 1460 | 1475 | **1605** |
| Decode 1/4/8 streams, tok/s | 41.0 / 72.9 / 90.2 | 41.9 / 72.0 / 91.3 | 42.0 / 73.4 / 92.9 |
| Greedy contract `token_sha` | `be6b87b2465d`/`ee8bd091ff17`/`46670d94e046` | identical | **identical** |

Reading:

- **On vs off: +9.9% (6.2K) and +8.8% (25K) prefill** — #83's claimed +9.0% reproduces almost exactly at our
  2200 MHz cap. Decode moves +1-2% (within spread; the patch is prefill-path).
- **Off vs M2: +0.8-1.0% prefill, hashes identical.** The gate-off path is not the M2 code: 0025's two-stage
  packed prompt blocks and 0026/0027's fixes are not behind `TF_GLM_ABSORB_MMA`, so a small gain there is
  expected and the identical hashes confirm the SIMT fallback is exactly the M2 arithmetic.
- **The on-leg hashes are unchanged, contrary to the expected fp32 rounding shift.** Not a contradiction: the
  mma path reorders fp32 *summation*, which moves low bits, and the recipe's own 2026-11-02 measurement of the
  same kernels found all ten greedy answers byte-identical with NLL 0.7523 vs 0.7535 — the rounding has not
  flipped any greedy argmax on these prompts. The contract stays pinned at `be6b87b2465d` /
  `ee8bd091ff17` / `46670d94e046` for a fourth leg.
- **Chase total: prefill +23.5% (6.2K) and +23.4% (25K) over the pre-chase base** (1305/1301 -> 1611/1605);
  25K TTFT 85.2 -> 68.7 s. At the 2200 MHz cap the pair now reads 1604-1611 tok/s — at the bottom edge of the
  README's official 1,601-1,812 band, which was measured on earlier stacks and (per pr-75) at 2.4-2.5 GHz.

The `tf137-m4` leg (2026-11-28) adds patch `0017` (#86, the one-kernel prompt expert path) on the same `.env`
and cap, after one nvcc build failure (the first of the chase: `prompt_down_n`'s renamed template body was
missing and the `DOWN_HEAD` `#undef` sat before the mixed-width down kernels — both fixed in `9a9433a`).
Medians of 3:

| Metric (median of 3) | tf137-m3-on (16 patches) | tf137-m4 (17 patches) | Δ | vs pre-chase base |
| --- | ---: | ---: | ---: | ---: |
| Prefill 6.2K words (~27.5K tok), tok/s | 1611 | 1662 | **+3.2%** | **+27.4%** |
| Prefill 25K words (~110K tok), tok/s | 1605 | 1632 | **+1.7%** | **+25.4%** |
| Decode 1/4/8 streams, tok/s | 42.0 / 73.4 / 92.8 | 42.1 / 72.6 / 89.3 | 1-stream parity; 4 and 8 within spread | parity |
| Greedy contract `token_sha` | identical to base | identical | unchanged | **unchanged, fifth leg** |

Reading:

- The 6.2K-word prompt (~27.5K tokens) is the closest comparison to #86's 32K-token test point: **+3.2%**
  against a claimed +6.3%. The PR body itself reports an earlier cut of the same change at +3.8% on the
  recipe-side stack, so our number is inside the range the PR reports for variations of the change; the
  +6.3% headline was consecutive windows on its author's stack (base first, not counterbalanced).
- 25K words (~110K tokens) reads +1.7%: the fused/compact split the patch optimizes is per-chunk work whose
  share of the pass shrinks as the fixed costs (which #80/#83 target) were already cut in earlier legs.
- Decode is a prefill-path patch and reads parity: 1-stream up a hair, 4 streams −1.1%, 8 streams −3.8% —
  all inside the pre-chase base's own 8-stream spread (89.1-93.5), with one 8-stream trial showing an
  elevated TTFT max (1.48 s vs the usual 1.24-1.27), consistent with a noisy trial rather than a regression.
- The three contract hashes are unchanged for the **fifth consecutive leg**.
- **Chase total: prefill +27.4% (6.2K) and +25.4% (25K)** (1305/1301 -> 1662/1632); 25K TTFT 85.2 -> 68.2 s.
  At the 2200 MHz cap the pair now reads 1624-1663 tok/s — inside the README's official 1,601-1,812 band.

The `tf137-m5` legs (2026-11-28) close the chase: patch `0018` (#61, the wide Q8 prefill tile) A/B'd on the
same `.env` and cap, `PROMPT_WIDE=0` then `=1`. Medians of 3:

| Metric (median of 3) | tf137-m4 (17 patches) | tf137-m5-off (18, tile off) | tf137-m5-on (tile on) | on vs off |
| --- | ---: | ---: | ---: | ---: |
| Prefill 6.2K words (~27.5K tok), tok/s | 1662 | 1655 | **1708** | **+3.2%** |
| Prefill 25K words (~110K tok), tok/s | 1632 | 1623 | **1706** | **+5.1%** |
| Decode 1/4/8 streams, tok/s | 42.1 / 72.6 / 89.3 | 41.9 / 71.7 / 89.8 | 41.8 / 74.1 / 93.2 | 1-stream parity; 4/8 read higher, inside the base band's spread |
| Greedy contract `token_sha` | identical | identical | **identical** | unchanged, sixth leg |

Reading:

- **25K words (~110K tokens): +5.1%** — at/above the PR's +4.2% at 64K; 6.2K (~27.5K tokens) +3.2% against
  +4.3% claimed at 32K. These are the first 1.3.x measurements of this tile (the PR's numbers were from the
  1.1.9-era recipe); both land at claim.
- Every prompt pass is a 2048-row pass (the engine's own chunking), so the ≥2048-rows guard fires on every
  pass — the gain is uniform, matching the table.
- Decode reads higher on the on-leg (4 streams +3.3%, 8 +3.8%) but the wide tile is prefill-only; those
  readings sit inside the base band's own spread (8-stream 89.1-93.5 across the chase), so treat as noise —
  direction only, no claim.
- The three contract hashes are unchanged for the **sixth consecutive leg**.
- `PROMPT_WIDE` ships default **1** (flipped after this A/B; `PROMPT_WIDE=0` reverts to the stock path with no
  rebuild). The on-leg is the measured-better configuration.
- **Chase final: prefill +30.9% (6.2K) and +31.1% (25K)** (1305/1301 -> 1708/1706); 25K TTFT 85.2 -> 65.0 s.
  At the 2200 MHz cap the pair reads 1705-1713 tok/s prefill — mid-band of the README's official 1,601-1,812,
  which was measured on other stacks at 2.4-2.5 GHz.


This report covers **all 15 open PRs**: the six chase candidates in the sections below, the other nine under
"The other nine open PRs".

The five engine PRs were each measured by their authors on a GB10 pair at **full clocks (2.4-2.5 GHz)**; our
pair runs capped at 2200 MHz, so expect their percentages to transfer roughly while the absolute tok/s stays
below their tables. All five claim bit-identical arithmetic, so the greedy `token_sha` contract
(`be6b87b2465d` / `ee8bd091ff17` / `46670d94e046` from the tf137 leg) must stay unchanged at every milestone —
that is the cheapest regression check for the whole chase.

## Claimed gains and dependencies

| PR | Gain claimed | Where it lands | Depends on |
| --- | ---: | --- | --- |
| #80 | prefill +6.7% (16K/64K), decode +1.6-1.9%, mixed TTFT −6.4% | `mla.cuh` only, +71/−30 | standalone |
| #81 | prefill +2.0-3.2% (16K/64K, alternated starts) | 3 patches, +494/−57 | #80 below it |
| #83 | prefill +9.0% (32K, gate on vs off) — largest single lever | 5 patches, +285/−46 | #80 + #81 below it (checked over `0001-0018` + #81 + #82) |
| #86 | prefill +6.3% (32K; earlier cut +3.8%) | 1 patch, +293/−110 | upstream pairing (`TF_GLM_PAIR_EXPERTS`, already in 1.3.7) |
| #61 | prefill +3.1-4.3% (4K-64K, measured on the 1.1.9-era recipe) — **now measured on 1.3.7 too: +3.2%/+5.1%** | 1 patch, +309/−7, opt-in knob | independent; shares `glm_mm.cu` with #83-0025 |
| #75 | no tok/s claim: hottest `acpitz` 94 C peaks -> 74 C steady, 0 host losses in the pinned era | recipe-only, `start.sh` +21 lines | none, no rebuild |

If the engine claims transfer stacked (each was measured with the earlier ones in place), prefill lands around
1305 x 1.3 = ~1700 tok/s on our pair, and decode gains only #80's ~2%.

### What each body actually measured

- **#80** (base = old stack through 0016, then this patch; medians of 3 cold runs per window): prefill 16K
  1209.2 → 1290.5, 64K 1226.9 → 1309.1, **+6.7%** both; range across four windows +5.5 to +7.6%. Decode
  prose/code +1.6%/+1.9% and mixed-50K TTFT −6.4% are single runs (direction only). Conversion unchanged
  value-for-value; the byte-at-a-time path is removed; loads are ordinary (PDL coherence), not `__ldg`; the
  8-byte loads rely on page strides that are multiples of 8.
- **#81** (alternated starts, base = through 0018, two pairs): 16K +2.8%/+2.0%, 64K +3.2%/+3.2%; the base
  side reproduced to 0.05-0.24% between starts. Fused output is byte-identical to `chunks_wide` +
  `tf_glm_merge` (`fusedSame`, 12 calls, counts 0..2051, 0xff-prefilled output buffers); contract records
  current on all five SMs at nvcc 13.3.1; the two 32-wide E4M3 forms sit at 248-255 registers/thread. Same
  pair, unattributed context: the 1.1.9-era recipe reads 1618.6 / 1644.6 tok/s at 16K/64K there.
- **#83** (the gate ablation, run on the 35-patch branch before the series was cut): 32K cold prefill
  1557.5 (row GEMVs) → 1697.3 (these GEMMs), **+9.0%**. 0025-0027 claim no separate speed (0025's sums are
  bit-identical). Series checked over 0001-0018 + #81 + #82: applies, builds, `glm-ref` 26 PASS.
- **#86**: 32K 1601.4 → 1702.8, **+6.3%** (consecutive windows, base first); an earlier cut on the
  recipe-side stack read +3.8%. The same restructure is in upstream review as `ashhart/TensorFold#4701` —
  drop ours when it lands. Expects #85 below it (already upstream in 1.3.7); the 35,941-token greedy hash
  matches the series baseline.
- **#61** (1.1.9-era recipe, matched cold requests): +3.1% (4K) / +4.3% (32K) / +4.2% (64K) on TTFT-side
  throughput; all 22 stock `glm_mm.cu` kernels byte-identical under the recipe's sm_121 flags. **Fresh 1.3.x
  measurements on a physical pair are still pending** — the least proven of the six.
- **#75** (thermal, not tok/s): hottest `acpitz` 94 °C peaks → 74 °C steady (89 °C under days-long 95% GPU
  load); GPU clocks 2.4-2.5 GHz and throughput unchanged; 6 worker losses in 4 days → 0 in the pinned era.
  Their pair served at 2.4-2.5 GHz pinned — the direct input for our M0 cap decision.

## Conflict surface (measured, not guessed)

Two churn measurements back this: upstream drift `81de26f6..b3366549` per file, and our own stack delta
`b3366549..tf137-ported` per file.

- **Zero upstream drift, zero of our delta:** `glm_glue.cu`, `glm_glue_num.cuh`, `glm_mm.cu`, `cuda_mm.zig`,
  `glm_ref_attn.zig` are byte-identical between `81de26f6` and `b3366549`, and our 11 patches never touched
  them. #83's 0023/0024/0025 and most of #61's kernel work apply onto our tree with essentially no conflict.
- **Dense three-way, small but crowded:** `mla.cuh` — upstream churn 27 lines, our 0001 delta +37,
  #80's whole patch (+71/−30) and #81's 0019 (the two lambdas become templates) all land here. Port #80
  before #81, exactly as the old stack did.
- **Our delta is real in:** `cuda_state.zig` (+68, from 0002/0003), `cuda_latent.zig` (+31, 0004),
  `cuda_glue.zig` (+5), `glm_glue_attn.cuh` (+18), `glm_glue_latent.cuh` (+14), contract files
  (`registry.zig`, `registry_joins.zig`, `pending_133.zig` — additive entries from 0004),
  `cuda_kv8_test.zig` (+222 of tests). #81's funding-policy change and #83's 0026/0027 both touch
  `cuda_state.zig`/`cuda_latent.zig` — moderate, sequential adaptation.
- **Biggest upstream drift:** `cuda_exl3.zig` moved 260 lines, `exl3_experts.cu` 163, `cuda_engine.zig` 123.
  #86 restructures the compact fallback inside that drift and expects the upstream pair layout, so it is the
  largest adaptation, and it has a supersession watch: upstream `ashhart/TensorFold#4701` is the same
  restructure in review — if it merges into a future 1.3.x, drop our port instead.

## Proposed stack order (new patches 0012-0022)

1. `0012` = #80 (mla.cuh 8-byte E4M3 loads) — rebase onto 0001's `PAGED8` changes in the same file.
2. `0013-0015` = #81 (0019 fused kernel, 0020 `fusedSame` test, 0021 six contract records incl.
   `glm_fused_records.zig` and `pending_133.zig` receipts).
3. `0016-0020` = #83 (0023 `latent_mma_kn/nk` GEMMs, 0024 PDL + `TF_GLM_ABSORB_MMA` gate, 0025 two-stage
   `glm_mm##B##_128s2` blocks, 0026 shape predicate, 0027 review fixes).
4. `0021` = #86 (one-kernel prompt expert path, adapted to upstream's pair layout).
5. `0022` = #61 (opt-in `glm_mm8_256s2` 256-row tile; after #83 so both `glm_mm.cu` changes stack).
6. Recipe-only, any time: **#75** into `start.sh` (+21 lines: cpufreq-detected efficiency-cluster cpuset,
   `TF_GLM_CPUSET=none` opt-out, no-op on homogeneous hosts). pr-75 branched from an older main (`a691916`),
   so only the pin block ports — the context-fit/L2PF deltas in its diff are branch-point noise.

Recipe side once the patches land: `ABSORB_MMA="${ABSORB_MMA:-1}"` knob passed as `TF_GLM_ABSORB_MMA` to both
ranks (0027's semantics: off when unset; the recipe passes 1 itself; both ranks must agree, fingerprint
carries it), `PROMPT_WIDE="${PROMPT_WIDE:-0}"` as `TF_GLM_PROMPT_WIDE`, plus `scripts/tests/absorb-mma-env.sh`
and `prompt-wide-env.sh` following the `l2pf-env.sh` pattern, and the passthrough in `start.sh` /
`start-tp4-switchless.sh`.

## Per-milestone verification plan

Each milestone: `zig fmt --check`, clean-apply check on a scratch v1.3.7 worktree, `DRY_RUN=1 ./start.sh`,
rebuild (~9 min), smoke, `scripts/bench.py --label <milestone>` on the same `.env`, then diff against the
previous leg. `token_sha` must equal the tf137 leg's three hashes at every step.

- **M0 — #75 alone** (no rebuild): watch hottest `acpitz` under a sustained decode load before/after; tok/s
  must not move. Then a user decision: if the 2200 MHz cap was set for thermal safety, re-test a higher cap
  with the pin live — this is potentially the largest real-world lever (their pair served 2.4-2.5 GHz pinned).
- **M1 — +#80:** expect ~+6-7% prefill, small decode gain.
- **M2 — +#81:** expect ~+2-3% prefill; `fusedSame` runs inside `tf-cuda-test glm-ref` on the image.
- **M3 — +#83:** bench with `ABSORB_MMA=0` and `=1`; the delta is the headline number. Also run
  `kernel-contract-limits` if the image ships it.
- **M4 — +#86:** expect ~+4-6% prefill on top.
- **M5 — +#61:** opt-in A/B (`PROMPT_WIDE=0/1`), same build.

## The other nine open PRs

| PR | What it is | v1.3.7 status | Port cost | Value on this pair | Trigger to port |
| --- | --- | --- | --- | --- | --- |
| #76 | Stripe TP traffic over all four RDMA devices: 7 engine patches, each a one-line cap or range bump (`zig/src/fabric/tp/roce_guard.zig`, `roce_multi_guard.zig`, `roce_multi_verbs.zig`, `config.zig` `TF_TP_ROCE_HCAS` `2,1,2` → `4,1,4`) + `start.sh` plumbing so `TF_TP_ROCE_HCA` reaches both ranks (before it, the explicit list reached only the CUDA path and NCCL) | not upstream (`config.zig:123` still `2, 1, 2`) | **near-clean apply**: the four target files have zero drift `81de26f6..b3366549` and zero of our delta | none — this pair runs one CX-7 cable per Spark (startup: 2 HCAs, 2 stripes a peer); the PR needs two cables (4 RDMA devices) | a second CX-7 cable per Spark, or a 4-rank pair |
| #51 | Opt-in compact committed snapshots: `TF_GLM_SNAPSHOT_FORMAT=committed` saves only each KDA layer's active FP32 recurrent bank, omits replay scratch; limited to unsharded TP2 in-memory snapshots; joins the rank fingerprint; ships an admission test and a `docs/speed/compact-snapshots/` harness | not upstream (`TF_GLM_SNAPSHOT_FORMAT` absent; 1.3.7 has `cuda_snapshot_layout/pages.zig`, the PR adds `cuda_snapshot_compact.zig`) | 1 patch +474/−6, host-side only; overlaps our 0002's `cuda_snapshot_layout.zig`/`glm_snapshot_host.zig` delta → moderate adaptation | snapshot disk size, not tok/s; opt-in (`legacy` stays default) | snapshot disk footprint becomes a pain on the pair |
| #45 | The experiment stack: 140 patch files, ~45.6K added lines — KV_SHARE/prompt_radix/learn/KV_SHARD + `tools/share_gate.py` (0140) | **mostly upstream**: `TF_KV_SHARE`, radix lookahead and learn-conversations are in 1.3.7 code; the KV_SHARD parts were deliberately dropped from our port | porting it back contradicts that decision; the one standalone piece is `tools/share_gate.py` (served exactness gate for kept-state changes, ~0 GPU cost) | kept-state exactness gating for TF_KV_SHARE experiments | only if we run TF_KV_SHARE/learn experiments and want the gate |
| #40 | Offline-validation docs: README entry + `docs/offline-validation.md` (+12 lines total); the tools moved to a standalone repo (`inference-validation-tools`) | docs-only | none | none | none |
| #11 | `TF_GLM_FILL_SLICE_MS`: a 4,096-row prompt chunk runs ~200 ms layer-slices between decode rounds instead of one atomic ~2.5 s step — in-engine fix for decode stalls under concurrent agentic load (solo benchmarks never show it) | not upstream (`TF_GLM_FILL_SLICE_MS` absent) | 1 patch +788/−50 (`cuda_engine/forward/follow/lanes/native` + tests); `cuda_engine.zig` drifted 123 lines upstream, our stack touches `cuda_lanes`/`cuda_native` → the largest adaptation of the nine | decode-latency fairness while long prompts fill; nothing solo | measured decode stalls during real multi-agent use that `PREFILL_SHARE`/`PREFILL_BUDGET` (recipe-level) do not fix |
| #84 | Two counters logging the EXL3 prompt-kernel vs compact-fallback split every 256 calls | not upstream | 1 patch +12 lines, one file | diagnostics only | while validating #86's port (reads the split out of the run log) |
| #85 | Draft pairing without tapped steps (DFlash2 + prompt-pair path together) | **already upstream** (`TF_GLM_PAIR_EXPERTS` in `cuda_engine/experts/forward/forward_pair/ranks.zig`) | none — and #86's dependency on it is already satisfied by 1.3.7 | in 1.3.7 already | — |
| #82 | Prompt chunk 2048 → 4096 rows | **already upstream** (`cuda_exl3.zig:232 prompt_rows = 4096`) | none | in 1.3.7 already; its body's measurement (32K: 1353.0 → 1422.9, **+5.2%**, on the fused stack) is part of why 1.3.7's prefill is where it is, and its partials note (`min(4096,512) == min(2048,512)`) is what #81's funding change builds on | — |
| #78 | PDL wait in `tf_glm_lat_write_fp8_paged` (+1 line) | **folded into our 0001** (all four paged writers open with `glm_pdl::enter()`) | none | done | — |

## Risks

1. **Register ceiling:** #81's two 32-wide E4M3 fused forms read 248-255 registers/thread at a 256 bound —
   they fit, but any widening shows spill there first; spill is not part of a contract record.
2. **mla.cuh three-way merge** (upstream 27 + ours 37 + #80's 71 lines in one region) — smallest conflict,
   densest file; do it first and keep the conversion path value-for-value.
3. **cuda_state.zig funding policy (#81)** is a behaviour change, not accounting: prefill partials become
   `nch * min(rows, 512)` rows; the pool accounting in our 0002/0003 must stay consistent with it.
4. **#86 supersession:** upstream #4701 in review; port it last so a merged #4701 costs the least rework.
5. **Contract records:** 0021 and #61 add records/receipts; our 0004 already holds entries in the same
   registry files — additive, but the five-SM receipts must be regenerated for our exact builds.
6. **Clock cap:** all claimed percentages come from unclocked pairs; if the 2200 MHz cap binds differently
   per kernel, the deltas shrink. M0's cap question decides how much of the ~+30% is reachable.
