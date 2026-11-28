# TensorFold 1.3.7 re-port (`tf137-recipe-port`)

Date: 2026-11-28
Recipe fork: `MykhailoTamarin/GLM-5.3-Flash-DGX-Sparks-1104`
Recipe upstream: `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104` (`main` = `6c55c20`, the fork's `main` was already identical)
Old engine pin: `81de26f649677aa72ae0034d4af6e010cd947038` (TensorFold 1.3.0-era)
New engine pin: `b336654937bfbee9035af9459f77c8d6fc8aebf1` (tag `v1.3.7`)

## Summary

The recipe carried 16 engine patches on `81de26f6`. Against clean `v1.3.7`:

- **3 patches are already upstream** (old `0001`–`0003`: EXL3 mixed bit widths, the 3-bit prompt kernels, and
  their tests). They are dropped, not re-ported.
- **1 patch is not upstream despite the brief's hint** (old `0014`, the DFlash2 selector's out-of-vocabulary
  guard): `dflash_select.zig` is byte-identical between `81de26f6` and `v1.3.7`, so the crash is still present.
- **2 patches are dropped with KV sharding** (old `0013`, `0016`). `v1.3.7` has no `kv_shard`, no `latPt`/`latPs`
  and no `Caches.shard`; old `0016` exists only to fix sharded latent pages. KV sharding is removed from the recipe
  as unsupported on 1.3.7.
- **11 base patches are re-ported** with sequential numbering `0001`–`0011`. The perf chase later added
  `0012`–`0018` from six upstream PRs (`docs/tf137-perf.md`); this report covers the base port and the
  pre-chase verification.

The default serving path is unchanged: `KV=fp8`, `KV_PAGES=on`, `TP=2`, `PARALLEL=auto`. The E4M3-on-pages path
(old `0004`–`0006`) is the critical re-port and is re-ported first.

## Engine delta (81de26f6 → v1.3.7)

`git rev-list --count 81de26f6..v1.3.7` = **3127 commits**. In the directories the patches touch, 1073 files
changed. Per-file drift for the re-port targets:

| File | 81de26f6 → v1.3.7 |
| --- | --- |
| `zig/src/families/glm/cuda_pages.zig` | 2/1 |
| `zig/src/families/glm/cuda_latent.zig` | 52/8 |
| `zig/src/families/glm/cuda_cache_shape.zig` | new file, 64 lines |
| `zig/src/families/glm/cuda_dsa_block.zig` | 116/40 |
| `zig/src/families/glm/cuda_state.zig` | 92/57 |
| `zig/src/families/glm/cuda_ranks.zig` | 108/8 |
| `zig/src/families/glm/cuda_exl3.zig` | 260/… |
| `zig/src/families/glm/cuda_lanes.zig` | 17/… |
| `zig/src/core/lane_stream.zig` | 99/… |
| `zig/kernels/cuda/common/mla.cuh` | 25/2 |
| `zig/kernels/cuda/glm_glue_attn.cuh` | 8/5 |
| `zig/kernels/cuda/glm_glue_latent.cuh` | 0/0 (unchanged) |
| `zig/src/families/glm/dflash_select.zig` | 0/0 (unchanged) |

The main structural change is `cuda_state.zig`: 1.3.7 moved page/cache sizing into `cuda_cache_shape.zig`
(`Shape`, `page_rows`, `latentRow`, `keyWidth`, `cacheAt`, `pageBytes`) and kept `Paged`/`State` in
`cuda_state.zig`. The old `0005`/`0006` patches sized pages directly in `cuda_state.zig`, so those hunks are
re-derived against `Shape`.

## Patch decision table

`git apply --check` on clean `v1.3.7`, in filename order:

- `0004`, `0010`, `0014`: clean.
- `0001`–`0003`: conflict because upstream already has the feature.
- `0005`–`0009`, `0011`–`0013`, `0015`, `0016`: conflict (context drift).

| Old | Subject | v1.3.7 status | Evidence | Action | New |
| --- | --- | --- | --- | --- | --- |
| 0001 | EXL3 mcg experts at any whole-bit width, mixed | **already upstream** | `cuda_exl3.zig:96-97` (`mixed_gu`, `mixed_d`), `exl3_experts.zig` (`uniform_k2_gu`, `uniform_k2_d`, `mixed_gu`, `mixed_d`), `load(..., mixed)` | drop | — |
| 0002 | common prompt kernels take 3-bit mcg | **already upstream** | `exl3_prompt.zig:77-78` (`gateup_k6`, `down_k6`), `exl3_experts.cu:409` (`tf_exl3_prompt_down_k6`) | drop | — |
| 0003 | tests: GLM EXL3 mixed widths and exl3-prompt-k6 | **already upstream** | `zig/tests/cuda/exl3_prompt_k6_tests.zig` exists; `git apply --check` reports "already exists" | drop | — |
| 0004 | E4M3 latent cache kernels on KV pages | downstream-only | `cuda_latent.zig:101` `error.Fp8OnPages`, `:130` same in `chunks`; `glm_glue_latent.cuh` has `tf_glm_lat_write`/`tf_glm_lat_write_fp8` but no paged writer; `mla.cuh:47` `chunks_wide` has no `PAGED8` | re-port; add `glm_pdl::enter()` to the paged writer (folds PR #78) | 0001 |
| 0005 | E4M3 sequences on KV pages | downstream-only | `Paged`/`State` are dense-only for `kv8`; `cuda_start.zig:60` refuses `Fp8OnPages`; no `test-glm-kv-pages-host` | re-port against `Shape`/`cuda_cache_shape.zig` | 0002 |
| 0012 | fix: waiting field in Pages and glm-exl3-layer args | still needed (reduced) | no `waiting` in `cuda_pages.zig`; its test-arg fixes are already upstream (`Kernels.load(..., null)`, `prompt.run(..., y, skip)`) | re-port the `waiting` field only; needed before old 0006's `noteWait` | 0003 |
| 0006 | E4M3 caches on KV pages (pool, launches, checks) | downstream-only | no paged glue functions; `latentWriteFormat`/`chunks` refuse pages; no paged contract records | re-port; add `Table.logical`, paged glue + records | 0004 |
| 0007 | lanes: reply grammar freed when its stream cannot start | still needed | `lane_stream.zig:107` still builds the grammar inside `Stream.init`'s argument list; only the constraint error frees it | re-port | 0005 |
| 0008 | reply the pool cannot hold opens with the pool's longest | still needed | no `replyFor` in `cuda_pages.zig` | re-port | 0006 |
| 0009 | server: 100 images, `TF_EXTRA_EOS`, `TF_THINK_OFF_SPLIT` | still needed | `cli.zig:398` caps `--vision-max-images` at 64; no `extra_eos.zig`/`think_off_split.zig` | re-port; adapt to new `Generation` fields | 0007 |
| 0010 | `TF_TOOL_CALL_GUARD=1` | still needed | no `tool_guard.zig`; applies cleanly | re-port | 0008 |
| 0011 | rejected tool envelope logging | still needed (reduced) | no `tool_guard.zig`; its EXL3 host changes are already upstream (`gateup_k6`/`down_k6`, `gateup_m`/`down_m`) | re-port server delta only | 0009 |
| 0013 | KV shard keeps each stream's latent rows on one rank | downstream-only | no `kv_shard` anywhere in `zig/src`; no `latPt`/`latPs` | **drop permanently**; remove `KV_SHARD` from the recipe | — |
| 0014 | DFlash2 selector skips candidate ids outside the vocabulary | **not upstream** | `dflash_select.zig` unchanged 81de26f6→v1.3.7; `:24` still `if (blk[j] < 0) continue`, no `prev >= VOCAB` guard, `:62` `prev = c[best].id` | re-port (applies cleanly) | 0010 |
| 0015 | E4M3 cache's token lists stay positions | still needed after 0004 | `cuda_latent.zig:95` `Table` has no `logical`; `cuda_sparse.zig:214` passes `t.pt` unconditionally; `cuda_dsa_block.zig:295-299` builds the pooled table without it | re-port | 0011 |
| 0016 | sharded cache's latent rows are written and read through the latent table | moot without 0013 | no `latPt`/`latPs`, no `Caches.shard` in v1.3.7 | drop with 0013 | — |

## Re-port notes

### 0001 (old 0004): E4M3 latent cache kernels on KV pages

- `mla.cuh`: add the `PAGED8` template parameter to `chunks_wide` (old patch applies cleanly; v1.3.7 still has
  `template <int HB, bool FP8 = false, int RW = 0, bool SPLIT = false>` and the same `paged` expression).
- `glm_glue_attn.cuh`: add `tf_glm_chunks_16_fp8_paged` and `tf_glm_chunks_32_fp8_paged`.
- `glm_glue_latent.cuh`: add `tf_glm_lat_write_fp8_paged`, opening with `glm_pdl::enter()` as its first
  statement. The old patch omitted the wait; PR #78 is exactly that fix and is folded in here rather than
  re-ported separately.
- `test-glm-pdl-scan` scans every `glm_*.cu`/`*.cuh` and asserts each kernel opens with `glm_pdl::enter()`, so
  this is a Mac-runnable check on the new writer.

### 0002 (old 0005): E4M3 sequences on KV pages

- `cuda_cache_shape.zig`: add kv8-aware sizing (`latentBytes8`, `cacheBytes8`, `cacheAt8`, `pageBytes8`) rather
  than changing the existing bf16 methods, so bf16 callers are untouched.
- `cuda_state.zig`: add `State.kv8`; `onPages` places `lc` (codes), `ls` (scales) and `pk` inside a kv8 page;
  add `initPagedFormat`, `pagedBytesOf`, `pageBytesOf`.
- `cuda_pages.zig`: `pageBytes(e)` uses `e.settings.kv8`; `pagedState` uses `initPagedFormat`.
- `cuda_start.zig`: allow `on`/`1`/`all` pages with `kv8`; unknown values are `error.BadKvPages` on every rank.
- `cuda_start_test.zig`, `glm_snapshot_host.zig`, `test-glm-kv-pages-host`: adapted tests.

### 0003 (old 0012): Pages waiting field

- Only `waiting: ?usize = null` on `Pages` remains; the EXL3 test-argument fixes are already upstream.
- It precedes old 0006 because that patch's `noteWait` references `waiting`.

### 0004 (old 0006): E4M3 caches on KV pages (pool, launches, checks)

- `cuda_latent.zig`: re-add `Table.logical`; `latentWriteFormat` accepts `scales != 0 && t.pt != 0`;
  `chunks` accepts E4M3 + pages and passes `scales`, `pt`, `pstep` to the paged kernels.
- `cuda_glue.zig`: declare `lat_write_fp8_paged`, `chunks_16_fp8_paged`, `chunks_32_fp8_paged`; allow dynamic
  shared memory for the chunk kernels.
- `cuda_dsa_block.zig`: `tables()` sets `logical = c.ls != 0`, using `l.row()` in place of `l.lw`; `writeLatent`
  passes the E4M3 page fields.
- `cuda_sparse.zig`: `selectTokensProfile` passes `0` instead of `t.pt` when `t.logical`, so
  `tf_glm_dsa_tokens` writes positions rather than page rows.
- Contract records: add the three new kernels to the registry (new `glm_kv_paged_records.zig`, joined into
  `registry_joins.cuda_after`, imported from `registry.zig`'s test block, plus `pending_133.zig`).
- `cuda_pages.zig`: pool admission notes waits (`noteWait`), `fits` takes `*Pages`, and `mapped` refuses page ids
  outside the pool.
- Tests: `cuda_pages_test.zig`, `cuda_kv8_test.zig`, `glm_snapshot_host.zig`.

### 0005 (old 0007): lanes grammar free

- `lane_stream.zig`: build the reply grammar before `Stream.init`, pass it in, and free it on an `init` failure.
  v1.3.7 already frees it when `h.constraint` itself fails; the leak on a later `init` failure remains.

### 0006 (old 0008): reply pool cap

- `cuda_pages.zig`: `replyFor` returns the pool's longest reply for a prompt; `cuda_lanes.zig` caps `max_new`
  before seating and logs the cap; `cuda_native.zig` and tests follow.

### 0007 (old 0009): server 100 images, EXTRA_EOS, THINK_OFF_SPLIT

- `cli.zig`: `--vision-max-images` 1..100.
- `extra_eos.zig`, `think_off_split.zig`, `think_off_split_test.zig`: new files.
- `chat.zig` / `chat_generation.zig`: add `.think_off_split` and `.extra_eos` to the `Generation` initializer;
  v1.3.7's initializer gained `report_seed`, `grammar`, `required`, `deadline_ns`.
- `root.zig`, `build/cuda.zig`: register the new test step `test-think-off-split-host`.

### 0008 (old 0010): tool-call guard

- Applies cleanly. New `tool_guard.zig`, plus `openai.zig`, `openai_calls.zig`, `tool_policy.zig`,
  `tool_stream.zig` hooks.

### 0009 (old 0011): rejected tool envelope logging

- Server delta only: `openai_calls.zig`, `server.zig`, `tool_guard.zig`, `tool_parse.zig`, `tool_policy.zig`.
- The EXL3 host/test changes in the old patch are already upstream.

### 0010 (old 0014): DFlash2 selector OOV guard

- Applies cleanly. `dflash_select.zig`: skip ids `>= df.VOCAB` and clamp a corrupt `prev` anchor.

### 0011 (old 0015): E4M3 token lists stay positions

- `cuda_dsa_block.zig`: the pooled-keys table carries the latent table's `logical` flag, so
  `tf_glm_dsa_tokens` writes positions for an E4M3 cache. Adapted to v1.3.7's `tables()` (`l.row()`, no
  `latPs`).

## Verification

### Clean v1.3.7 apply

Clean worktree `../tf137-port/tf137-verify` at `v1.3.7` (`b3366549`). Each patch was checked and applied in filename
order:

| New | Old | `git apply --check` | `git apply` |
| --- | --- | --- | --- |
| 0001 | 0004 | pass | pass |
| 0002 | 0005 | pass | pass |
| 0003 | 0012 | pass | pass |
| 0004 | 0006 | pass | pass |
| 0005 | 0007 | pass | pass |
| 0006 | 0008 | pass | pass |
| 0007 | 0009 | pass | pass |
| 0008 | 0010 | pass | pass |
| 0009 | 0011 | pass | pass |
| 0010 | 0014 | pass | pass |
| 0011 | 0015 | pass | pass |

After applying all 11 base patches, `git diff tf137-ported` is empty: the patch series reproduces the re-ported engine
tree exactly. (The chase's `0012`-`0018` were verified the same way, tree-identical at every milestone.)

`zig fmt --check build.zig zig`: pass.

### Recipe tests

| Command | Result |
| --- | --- |
| `bash -n start.sh stop.sh scripts/*.sh scripts/tests/*.sh` | pass |
| `python3` AST parse of `scripts/*.py` | pass |
| `scripts/tests/patch-numbers.sh` with `/opt/homebrew/opt/findutils/libexec/gnubin` on `PATH` | pass |
| `bash scripts/tests/run.sh` with the same `PATH` | fails on macOS at `cache-min.sh` (bash 3.2 has no negative array subscripts) |

Under macOS bash 3.2 / BSD awk, `context-fit.sh`, `graft.sh`, `nccl-ifname.sh` and `patch-numbers.sh` pass;
`cache-min.sh` (negative array index), `l2pf-env.sh` (BSD awk regex parsing) and `memguard-detached.sh` (macOS fd
semantics) fail. These are pre-existing limitations of tests written for the Linux Sparks, not failures of this
re-port; on the recipe's Linux target `run.sh` is expected to pass.

### Host tests (clean patched tree, macOS, Zig 0.17.0)

| Step | Result |
| --- | --- |
| `zig build test-glm-pdl-scan` | pass |
| `zig build test-glm-pages-host` | pass |
| `zig build test-glm-kv-pages-host` | pass (E4M3 pages, admission, refusals) |
| `zig build test-glm-snapshots-host` | pass (23 tests, including the E4M3 paged keeps) |
| `zig build test-glm-startup-host` | pass |
| `zig build test-glm-exl3-prompt-host` | pass |
| `zig build test-cuda-disk-open-host` | pass |
| `zig build test-glm-fp8-kv-host` | pass (substitute for `test-kv-pool`) |
| `zig build test-glm-disk-host` | pass (substitute for `test-learn-recovery`) |
| `zig build test-think-off-split-host` | pass |
| `zig build test-tool-parse-host` | pass (110 tests) |
| `zig build test-kv-pool` | step absent in v1.3.7 and in 81de26f6 |
| `zig build test-learn-recovery` | step absent in v1.3.7 and in 81de26f6 |

The first `test-glm-fp8-kv-host` run caught a missed signature change in old 0006's E4M3 test (`selectTokens` gained a
`Geometry` argument in v1.3.7); patch 0004 was amended and the test passes.

## Not runnable on Mac

Measured later on the DGX pair (see "GPU check on the pair" below): the Docker build of the base 11 patches with nvcc, the
rank start and the API smoke test all succeeded; prefill and decode were benchmarked on both legs. Each chase
milestone (`0012`-`0018`) repeated the cycle on the pair — `docs/tf137-perf.md` has every leg.

Still not run anywhere:

- `./stop.sh`'s full drain path under fault conditions, memguard stop events.
- The tool-call guard and `THINK_OFF_SPLIT` against a live agent client.
- The TP=4 launchers (`start-tp4*.sh`): not exercised on 1.3.7; the KV_SHARD removal touched `start-tp4-switchless.sh`.

## GPU check on the pair

First real build of the re-ported kernels (nothing needed nvcc on macOS). On the pair (spark-6b20 head, gx10-abdb
worker, ConnectX-7 link, GB10 clocks capped at 2200 MHz, `.env` with `PARALLEL=8`, `HEAD=q8`,
`MEMORY_RESERVE_GIB=6.5`, `L2PF=1`, `MAX_TOKENS=65536`, DFlash2 4-bit):

- `docker build`: 553.9 s, the base 11 patches applied in filename order, `tensorfold-native 1.3.7`, image
  `tensorfold-glm53-spark:c5ae2d15467a`.
- Start: both ranks up, RoCE all-gather on 2 HCAs, KV pool 4,946 pages = 2,532,352 tokens, loaded in 126.4 s,
  greedy smoke test passed.
- Both legs measured with `scripts/bench.py` (fresh random prefill content, fixed decode prompts, greedy,
  thinking off, 3 trials a point; `docs/speed/bench-*.json`).

| Metric (median of 3) | baseline `81de26f6` + 16 patches (1.3.0) | `b3366549` + 11 base patches (1.3.7, pre-chase) |
| --- | ---: | ---: |
| Prefill 6.2K words, tok/s | 1307 | 1305 |
| Prefill 25K words, tok/s | 1311 | 1301 |
| Decode 1 stream, total tok/s | 42.3 | 41.2 |
| Decode 4 streams, total tok/s | 74.4-78.1 | 69.7-75.4 |
| Decode 8 streams, total tok/s | 90.1-93.5 | 89.1-90.4 |
| Decode TTFT max (4 streams) | 0.60-0.64 s | 0.60-0.64 s |

Reading:

- Prefill is at parity (within trial noise). The old stack's `ABSORB_MMA` prompt GEMMs (open PR #83) are **not**
  upstream in 1.3.7 and not in this stack, and no prefill loss shows — either the 1.3.0-era +8% did not reproduce at
  the 2200 MHz cap, or the 1.3.7 prompt path already covers it.
- Decode is at parity at 1 and 8 streams. The 4-stream leg reads ~5% lower on this run, inside the two runs' combined
  spread (baseline's own trials span 74.4-78.1, tf137's 69.7-75.4); no regression signal, no gain.
- Neither leg reproduces the README's official numbers (1,601-1,812 tok/s prefill, 105-106 tok/s at 8 streams): those
  were measured on an earlier stack and conditions, and both legs today are clock-capped at 2200 MHz. The legs match
  each other, which is what this re-port had to show.
- The greedy `token_sha` contract on the tf137 leg recorded `prose=be6b87b2465d`, `code=ee8bd091ff17`,
  `boundary=46670d94e046` (the baseline leg's contract lines were not captured in the run log; re-run
  `scripts/bench.py --label tf130-contract` on the old pin to diff them if wanted).

Conclusion: the re-port builds and serves, and the default `KV=fp8` + `KV_PAGES=on` path performs at parity with the
old pin on the same pair. The perf chase then took prefill from that parity baseline to **+30.9-31.1%** (1708/1706
tok/s at the same 2200 MHz cap) with patches `0012`-`0018`, contract hashes unchanged — `docs/tf137-perf.md` has
every leg.

## Open PR triage

The 15 PR heads were fetched from `upstream` into `pr-<n>` refs and each was verified against the clean v1.3.7 tree
(`b3366549`) by symbol search on 2026-11-28: upstream `main` is still `6c55c20`, none of the PRs is merged, and the
open-PR list from the GitHub API matches the 15 fetched heads exactly (`86 85 84 83 82 81 80 78 76 75 61 51 45 40 11`,
head SHAs unchanged). The PR branches are based on the old recipe main (the 1.3.0 stack), so their patch files do not
apply to 1.3.7 directly; the recommendations are about re-porting, not cherry-picking.

| PR | Title | v1.3.7 status | Evidence | Recommendation |
| --- | --- | --- | --- | --- |
| #86 | glm: the prompt's expert path in one kernel (0030) | not upstream | `TF_EXL3_PROMPT_NBA`/`DN`/`GU` absent; the target files exist in 1.3.7 (`exl3_experts.cu`, `exl3_prompt.cuh`, `cuda_exl3.zig`), so a port is adaptation, not creation | **ported as `0017`** (measured +1.7-3.2%) |
| #85 | glm: draft pairing, no tapped steps (0029) | **already upstream** | `TF_GLM_PAIR_EXPERTS`/`pair_experts` across `cuda_engine.zig`, `cuda_experts.zig`, `cuda_forward.zig`, `cuda_forward_pair.zig`, `cuda_ranks.zig` | drop |
| #84 | glm cuda: an EXL3 prompt path counter (0028) | not upstream | the `exl3 prompt path:` log line is absent | drop (diagnostic only) |
| #83 | glm cuda: the prompt's absorb-MMA GEMMs (0023-0027) | not upstream | `TF_GLM_ABSORB_MMA` and `tf_glm_latent_mma_kn/nk` absent; the two-stage packed prompt blocks (0025) absent from `cuda_mm.zig`/`glm_mm.cu` | **ported as `0016`** (measured +9.9%/+8.8% gate on/off) |
| #82 | glm cuda: a prompt chunk takes 4096 rows (0022) | **already upstream** | `cuda_exl3.zig:232 pub const prompt_rows = 4096` (upstream moved the constant from `cuda_state.zig` to `cuda_exl3.zig`) | drop |
| #81 | glm cuda: the fused prompt-chunk kernel (0019-0021) | not upstream | `tf_glm_chunks_{16,32}{,_fp8,_fp8_paged}_fused` absent; `zig/src/core/contract/` has `dsv41_fused_records.zig` and `lane_fused_records.zig` but no `glm_fused_records.zig` | **ported as `0013`-`0015`** (measured +3.4-3.6%) |
| #80 | glm cuda: the prompt chunk's E4M3 keys load eight bytes at a time (0017) | not upstream | `mla.cuh` FP8 loads stay two bytes: no `ldg8`/`ulonglong` vector loads | **ported as `0012`** (measured +7.6-8.5%) |
| #78 | glm cuda: `tf_glm_lat_write_fp8_paged` opens with the PDL wait (0018) | **folded into 0001** | clean 1.3.7 has no paged writer at all (it is a downstream function); our re-ported `glm_glue_latent.cuh` opens all four writers with `glm_pdl::enter()` | drop (done) |
| #76 | GB10 pair: stripe TP traffic over all four RDMA devices (0017-0022) | not upstream | `roce_verbs.zig:4 pub const max_hcas = 2` in 1.3.7; the PR raises it to 4 (6 engine patches + launcher plumbing) | hold: this pair runs 2 HCAs per rank; only useful if a 4-HCA pair appears |
| #75 | start.sh: pin ranks to GB10 efficiency cores | recipe-only, absent here | our `start.sh` has no cpufreq/taskset pin; the PR pins every rank to the A725 efficiency cluster (detected via `cpuinfo_max_freq <= 3.0 GHz`): acpitz 94 C -> 74 C sustained with no throughput change (backport of ashhart/TensorFold#1033) | **ported (M0, `TF_GLM_CPUSET`)**; on this pair CPU temperatures dropped |
| #61 | Add an opt-in 256-row Q8 prefill tile for GB10 (0017) | not upstream | `TF_GLM_PROMPT_WIDE` absent; `TF_GLM_WIDE_EXPERT_TILE` in 1.3.7 is the decode-window tile (#4565), a different setting — no overlap | **ported as `0018`** (A/B: +3.2%/+5.1%); ships on in this recipe |
| #51 | Add opt-in compact committed snapshots (0017) | not upstream | `TF_GLM_SNAPSHOT_FORMAT` absent; 1.3.7 has `cuda_snapshot_layout.zig`/`cuda_snapshot_pages.zig`, the PR adds `cuda_snapshot_compact.zig` | optional (opt-in disk-size feature; ships its own validation harness) |
| #45 | RTX stack plus TF_KV_SHARE/KV_SHARD/LEARN (0122-0140) | mostly upstream | `TF_KV_SHARE` in 1.3.7 code (`zig/build/cuda.zig`, `glm_pages_host.zig`, `kv_pool.zig`, ...); `prompt_radix` lookahead present (`rules.lookahead`); learn-conversations present | drop; only `tools/share_gate.py` (0140) may be worth lifting |
| #40 | Link standalone offline inference validation tools | docs-only | diff is `README.md` (+4 lines) and `docs/offline-validation.md` (+8 lines); no engine patches | drop/wait |
| #11 | glm cuda: a prompt chunk runs slices between decode rounds (0017) | not upstream | `TF_GLM_FILL_SLICE_MS` absent; the recipe's `PREFILL_SHARE`/`PREFILL_BUDGET` cover the same scheduling need | drop/wait (superseded by the prefill share) |

Re-port shortlist if performance is chased later, in order: **#83** (absorb-MMA prompt GEMMs — the biggest expected
prefill lever), **#80** (E4M3 8-byte loads — decode), **#81** (fused prompt chunk), **#86** (one-kernel expert path),
**#61** (opt-in wide prefill tile). **#75** is a launcher-only thermal win with no engine risk. *(Update
2026-11-28: the chase ran — all six are now ported and measured, `docs/tf137-perf.md` has every leg; prefill
+30.9-31.1% over the parity baseline above.)* The follow-up requirements report lives in `docs/tf137-perf.md` and
covers all 15 open PRs: the six chase candidates in detail, the other nine with status, port cost and trigger.

## Risks and blockers

1. **E4M3 page sizing** against `Shape`/`cuda_cache_shape.zig`: the highest-risk change. If the path cannot be
   re-ported correctly, the recipe stays on `KV=fp8` + `KV_PAGES=on` only if the path is verified; it is not
   switched to another KV mode.
2. **Contract records** for the three new kernels: a missing or mis-shaped record breaks the contract tests and
   the build.
3. **Server patch adaptation** (old 0009): `Generation` gained four fields in 1.3.7.
4. **KV sharding removed**: `KV_SHARD` disappears from `config.sh`, `prepare.sh`, `start.sh`,
   `start-tp4-switchless.sh` and `scripts/tests/kv-shard-config.sh`. This is an intentional feature removal, not
   a default change.
5. **macOS host-test coverage**: some steps may need Linux/nvcc; those are recorded as not runnable, not as
   failures.
