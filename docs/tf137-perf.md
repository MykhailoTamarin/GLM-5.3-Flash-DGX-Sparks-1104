# Perf chase: what the re-port needs

Status: report only, nothing ported yet. Base: `tf137-recipe-port` @ `9b307fd` (TensorFold `b3366549` + 11
patches), pair baseline in `docs/tf137-port.md` ("GPU check on the pair"): prefill ~1305 tok/s, decode 41 /
70-75 / 89-90 tok/s at 1/4/8 streams, both legs clock-capped at 2200 MHz.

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
| #61 | prefill +3.1-4.3% (4K-64K, measured on the 1.1.9-era recipe; fresh 1.3.x pair numbers pending) | 1 patch, +309/−7, opt-in knob | independent; shares `glm_mm.cu` with #83-0025 |
| #75 | no tok/s claim: hottest `acpitz` 94 C peaks -> 74 C steady, 0 host losses in the pinned era | recipe-only, `start.sh` +21 lines | none, no rebuild |

If the engine claims transfer stacked (each was measured with the earlier ones in place), prefill lands around
1305 x 1.3 = ~1700 tok/s on our pair, and decode gains only #80's ~2%.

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
