# Why 1.3.0 → 1.3.7 moved nothing — and whether the patch stack overrode upstream gains

Date: 2026-11-28 · Branch: `tf137-recipe-port` (this file lands there)
Old pin `81de26f6` (= the direct parent commit of tag `v1.3.0`), new pin `b3366549` (= tag `v1.3.7`),
upstream delta between them **3,127 commits**. Measured record: `docs/tf137-port.md` (re-port, parity
baseline) and `docs/tf137-perf.md` (the chase: 1,305/1,301 → 1,708/1,706 tok/s prefill, decode parity,
`token_sha` unchanged through seven legs).

Method: read-only git archaeology in the engine clone (`git log`/`git show`/`git grep` at tags
`v1.1.9`…`v1.3.7` and across all refs) plus the recipe repo's own patch-stack history. The pair was not
touched and no benchmarks were run; every number cited below comes from the two measured-record docs or
from PR bodies quoted in them.

## Verdict

**The upgrade itself was lateral for GLM-5.3-Flash on CUDA because the performance this recipe cares about
never came from upstream.** All four downstream kernel families that produced the chase's +31% — the
absorb-MMA prompt GEMMs, the fused prompt chunk, the 8-byte E4M3 loads and the wide Q8 tile — are absent
from every upstream tag from `v1.1.9` through `v1.3.7` (`git log --all -S` finds them only in our ported
commits). They lived as recipe patches until the 1.3.0 re-base (`80681fa`) deleted the whole downstream
stack — 113 patch files, among them the absorb-MMA, 8-byte-load, one-call-expert and two-stage-packed
patches — and nothing re-ported them until the chase. So the 1.3.0→1.3.7 comparison measured upstream
against upstream: parity is the expected result, not a mystery. We did **not** override anything: the
three-way overlap between our 18 patches and the 3,127-commit delta is complementary or disjoint in every
file (clean 1.3.7 has no paged-E4M3 writer at all to override, `cuda_latent.zig:101` still refuses it),
and every patch applied cleanly onto clean `v1.3.7` with the tree verified identical at every milestone.
What 1.3.1→1.3.7 did ship for this family is real but either off-by-default behind knobs the recipe never
enabled (H2, ranked below), or small default-on decode work that the parity legs already contained.

---

## H1 — 1.3.1..1.3.7 contains no prefill/decode perf work for this family/config

CHANGELOG.md sections for 1.3.1–1.3.6 were mined (engine clone, `git show v1.3.7:CHANGELOG.md`), and every
candidate line was cross-checked against commit presence per tag. GLM-relevant perf lines only:

| Release | Line (family · backend · knob) | On our path? |
| --- | --- | --- |
| 1.3.1 | nothing for GLM CUDA | — |
| 1.3.2 | GLM CUDA: expert form raced classic vs factored per decode-window width (#3249) — default-on | yes, decode; small |
| 1.3.2 | GLM CUDA: decode-window EXL3 experts launch on the 16-pair item plan (#2044) — default-on | yes, decode; small |
| 1.3.3 | GLM Metal vectorized prompt/KDA (#3921), DFlash2 inactive-row skip (#4257) | no (Metal) |
| 1.3.4 | GLM TP=2 prefill: `TF_GLM_PAIR_EXPERTS=1` paired 128-row expert items (#4493, #4619) — **opt-in** | gated, see H2 — NVFP4-only, no-op on EXL3 |
| 1.3.4 | GLM TP=2 prefill: `TF_GLM_INDEX_SPLIT` local indexer rows (#4510) — opt-in threshold, default unchanged (2048) | yes, prefill; off by default |
| 1.3.4 | GLM CUDA prefill: dense attention covers rows sparse skips; projections nothing reads are skipped (#4499) — default-on | yes, prefill; already in our parity legs |
| 1.3.4 | GLM CUDA: long-window (1,040,384-token) drafted decode index scores via `tf_glm_index_scores`, 13.8% at TP=4 (#3689) | only drafted decode at ~1M windows |
| 1.3.5 | GLM CUDA: `TF_GLM_MOE_DIRECT=1` decode-window EXL3 experts without row copies (#3659) — **opt-in** | yes, decode; off by default |
| 1.3.5 | GLM CUDA: PDL policy below sm_90 + Q4 draft-head plain launch (#4321) — default on GB10 unchanged | yes, but no default change |
| 1.3.6 | GLM Metal TFQ3 load + kernels (#4953), short-remaining-work-first prefill (#3903) | no (Metal) |
| 1.3.7 | `TF_CUDA_SCHED=blocking` frees the spun core on a GB10 (#5165) — opt-in, host-side | host-side, see H2 |
| 1.3.7 | `TF_GLM_KEEP_SEQS` (#4809) — opt-in, allocation latency not throughput | marginal |
| 1.3.7 | TFQ3 GLM decode row-parity (#4996) — TFQ3 checkpoints only | no (recipe runs EXL3) |
| 1.3.7 | mHC bodies moved to `common/mhc.cuh`, SASS unchanged at sm_121 (#5164); PDL host guard (#5381) | refactor/correctness, not speed |

**Verdict: confirmed.** There is no on-by-default prefill kernel work for GLM-5.3-Flash CUDA anywhere in
1.3.1→1.3.7; the one prefill family (1.3.4's #4493/#4510/#4499) is either opt-in, NVFP4-gated, or a
default-unchanged threshold. Decode got modest default-on items (1.3.2's #3249/#2044) that were already
inside the parity legs — consistent with decode reading parity-to-slightly-lower against 1.3.0: whatever
those gains are worth on this pair, they are inside the legs' spread.

## H2 — 1.3.7 carries improvements behind knobs this recipe never enabled

Knob inventory diff between the pins: `TF_GLM_*` symbol sets extracted from the engine tree at
`81de26f6` and `b3366549`, plus the `profile.zig` diff (new switches `TF_GLM_PAIR_EXPERTS`,
`TF_GLM_VISION_FUSED`, `TF_QWEN_PDL`, `TF_QWEN_KV_HOST`, `TF_CUDA_POOL_AFTER_WARMUP`,
`TENSORFOLD_LFM3_KV_PAGES`, `TF_Q27_MTP_GPU_PICK`, `TF_DSV41_COPY_DRAFTER`). Nothing that our stack had
enabled was removed; the recipe's `.env`/`config.sh` set none of the new knobs. Ranked by ablation value
for **this** stack (EXL3 4-bit, TP=2, GB10 pair, 2200 MHz cap):

| Rank | Knob | What it does | Lives in | Default | Applies here? |
| --- | --- | --- | --- | --- | --- |
| 1 | `TF_GLM_INDEX_SPLIT` (1.3.4 #4510) | Keeps indexer scores/pools/token rows local per rank below a prompt position instead of blocking all-gathers at 2048 | `zig/src/platform/environment.zig:353`, `glm_family_host.zig` | 2048 | yes — prefill, TP=2 is exactly its target |
| 2 | `TF_GLM_MOE_DIRECT` (1.3.5 #3659) | A decode window's EXL3 experts run without their two row copies and the shared-expert slot write, bit-equal | `zig/src/families/glm/cuda_forward.zig:51,118-119`, `cuda_moe.zig`, `cuda_exl3.zig` | 0 | yes — decode EXL3 |
| 3 | `TF_CUDA_SCHED` (1.3.7 #5165) | `blocking` frees the CPU core the driver's spin-wait burns on a GB10; identical tokens | `zig/src/platform/environment.zig:75` | unset (driver auto) | host side of an 8-stream server |
| 4 | `TF_GLM_WIDE_EXPERT_TILE` (1.3.6-era #4565) | Decode-window expert tile — a **decode** knob, distinct from our prefill `TF_GLM_PROMPT_WIDE` (#61) | `zig/src/platform/environment.zig:209`, `cuda_experts.zig` | 0 | yes, decode |
| 5 | `TF_QMMF_HALF_BN` (1.3.6 #4533) | Half-column (32-wide) tiles for FP4/FP8 GEMVs on many-SM GPUs | `zig/kernels/cuda/qmmf` | off | maybe — "GB10 behaviour unchanged when off"; cheap A/B |
| 6 | `TF_GLM_PAIR_EXPERTS` (1.3.4 #4493/#4619) | Paired prompt chunks share one 128-pair routed-expert pass — the changelog's "+15% at 2K, +5% at 8K/32K on two GB10s" | `zig/src/core/profile.zig:173`, `cuda_forward.zig:191`, `cuda_forward_pair.zig:42-45` | 0 | **no-op on this checkpoint**: the gate is `m.exl3 == null and m.tfq3 == null and m.routed.format == .nvfp4` — our experts are EXL3, so the joint path never selects |
| 7 | `TF_GLM_EXPERT_FORM` (1.3.2 #3249) | Pins classic/factored instead of racing them at load | `environment.zig:217` | unset = race | near-zero: the race already keeps the faster form per width; pinning only shortens load |
| 8 | `TF_GLM_KEEP_SEQS` (1.3.7 #4809) | A released stream's sequence stays for its next request | `cuda_engine.zig` | off | latency, not tok/s |
| 9 | `TF_GLM_DSCORES` (1.3.4 #3689) | Long-window drafted decode index scores on `glm_index_scores` | `cuda_forward.zig:50,112` | **on** since 1.3.7 | already active; nothing to enable |

**Verdict: confirmed in the weak sense.** 1.3.7 does carry improvements behind knobs, but none is a
sleeping giant for this stack: the two plausible prefill/decode levers (ranks 1–2) are unmeasured on a
GB10 pair, and the changelog's headline prefill number (+15%) belongs to a knob that structurally cannot
fire on an EXL3 checkpoint.

## H3 — our 11 base patches did not override 1.3.7 improvements

Three-way overlap: files changed both by our patches and by `81de26f6..b3366549` (upstream churn numbers
from `docs/tf137-perf.md` "Conflict surface", re-verified by reading each diff):

| File | Upstream changed (1.3.0→1.3.7) | Our patches there | Relationship |
| --- | --- | --- | --- |
| `zig/kernels/cuda/common/mla.cuh` | ~27 lines: header comment + `tf_mla::merge_sink` (b3366549:536, ERNIE-5.5 sink-merge work, #5084) — **the `chunks_wide` template is untouched** (its signature `template <int HB, bool FP8 = false, int RW = 0, bool SPLIT = false>` is identical at both pins, 81de26f6:47) | 0001 adds the `PAGED8` parameter + paged glue decls inside `glm_attn`; 0012 rewrites `chunks_wide`'s E4M3 loads | **disjoint** — different namespaces/functions; upstream's merge_sink carried intact |
| `zig/src/families/glm/cuda_cache_shape.zig` | new file in 1.3.7 (`Shape`, `page_rows`, `latentRow`, `keyWidth`, `cacheAt`, `pageBytes`) | 0002 **adds** `latentBytes8`/`cacheBytes8`/`cacheAt8`/`pageBytes8` beside the bf16 methods | **complementary** — the bf16 Shape work our hunks sit next to is preserved verbatim |
| `zig/src/families/glm/cuda_state.zig` | 92/57: sizing moved into `cuda_cache_shape.zig`, `Paged`/`State` kept | 0002/0003 add `State.kv8`, `initPagedFormat`, `pagedBytesOf`, `waiting` | **complementary** (additive around the refactor) |
| `zig/src/families/glm/cuda_dsa_block.zig` | 116/40 (incl. `tables()` moving to `l.row()`, no `latPs`) | 0011 carries the pooled table's `logical` flag, written **against** the new `tables()` | **complementary** — adapted to, not reverted |
| `zig/src/families/glm/cuda_latent.zig` | 52/8; both pins still refuse E4M3-on-pages (`error.Fp8OnPages` at b3366549:101 and :130) | 0004 opens exactly the paged+E4M3 case (`Table.logical`, paged glue) | **complementary** — dense paths byte-identical |
| `zig/src/families/glm/cuda_pages.zig` | 2/1 (trivial) | 0003/0006 add `waiting`, `noteWait`, `replyFor` | disjoint/additive |
| `zig/kernels/cuda/glm_glue_attn.cuh` / `glm_glue_latent.cuh` | 8/5 and 0/0 | 0001 adds paged kernel declarations/writers | additive; clean 1.3.7 has **no** paged writer to override |
| `zig/src/core/lane_stream.zig` | 99/… incl. freeing the grammar when `h.constraint` fails | 0005 fixes the *other* leak (a later `Stream.init` failure) | complementary by design |
| `zig/src/families/glm/cuda_exl3.zig` (260), `cuda_engine.zig` (123) | biggest upstream drift | none of the 11 base patches touch them | **disjoint** |

Two structural guarantees back the table. First, every patch was `git apply --check`-clean on pristine
`v1.3.7` and applied in filename order, with `git diff tf137-ported` empty afterwards and the tree
re-verified identical at every chase milestone (`docs/tf137-port.md` "Clean v1.3.7 apply") — upstream
hunks are carried, not replaced. Second, the chase patches (0012, 0016–0018) target code that has never
existed upstream in any release: `git log --all -S` on the engine clone finds `latent_mma`,
`glm_mm8_256s2`, `chunks_16_fp8_fused` and `TF_GLM_PROMPT_WIDE` only in our own port commits.

**Verdict: nothing was overridden.** The overlaps are complementary (0002 vs `Shape`, 0011 vs the new
`tables()`) or disjoint (`mla.cuh`); the E4M3-pages patches (0001–0004) could not have replaced an upstream
implementation because clean 1.3.7 has none — it refuses the mode by name.

## H4 — the gains upstream once had were lost before 1.3.0 (the lineage went backwards)

Refined by the archaeology: **the kernels were never upstream — they were downstream recipe patches, and
the recipe dropped them at the 1.3.0 re-base.**

- Upstream tags: `git grep` at `v1.1.9`, `v1.2.10`, `v1.3.0`, `v1.3.7` finds zero occurrences of
  `latent_mma`, `glm_mm8_256s2`, `chunks_16_fp8_fused` and `TF_GLM_PROMPT_WIDE` at every one of them, and
  `git log --all -S` over the full history finds these symbols only in our ported commits. Upstream did
  not lose these kernels between releases because it never had them.
- The recipe's pre-1.3.0 stack had them: recipe commit `80681fa` ("Update TensorFold to 81de26f6 and port
  13-patch stack") deletes **113** patch files, among them `0041-glm-cuda-TF_GLM_ABSORB_MMA-1…`
  (= today's #83/0016), `0005-…latent-attention-reads-FP8-key-tiles-in-8-b…` (= #80/0012),
  `0007-…a-prompt-pass-s-EXL3-experts-in-one-call…` (= #86/0017), `0009-…packed-prompt-matmuls-in-two-stages…`
  (= #83's 0025), `0100-…decode-dense-linears-at-a-deeper-cp-async-pipeline…` and
  `0110-…TF_GLM_CHUNK_SOLO…`. The recipe's own `.env` comment records the same decision ("the old
  patch-era switches (ABSORB_MMA, W8A8, CE_EXCHANGE, …) are no longer read by the engine"), and
  `config.sh:291` still carries the old stack's measurement ("ABSORB_MMA=1 … prefill 1,503 → 1,623 tok/s").
- That is exactly what pr-83's 0023 comment means by "**1.3.0 dropped the kernels**"
  (`pr-83:patches/engine/0023-…:234`: "The recipe measured this as +8.0% prefill with identical answers
  (ABSORB_MMA); 1.3.0 dropped the kernels.") — the recipe's move to 1.3.0 dropped them, and the PR author
  re-created them downstream.
- The 1.1.9-era recipe state `f350cd3e` is an upstream `main` commit of the v1.2.0/v1.2.1 era (ancestor of
  `v1.3.0`); its measured 1,618/1,644 tok/s (quoted in `docs/tf137-perf.md`, pr-81's body) was that
  author's pair running a 1.1.9-era recipe stack — i.e. with the downstream patches present, not because
  upstream 1.1.9 was faster. The recipe's own 2026-11-02 measurement of the same absorb-MMA kernels found
  all ten greedy answers byte-identical (NLL 0.7523 vs 0.7535) — `docs/tf137-perf.md` "tf137-m3" reading.
- Upstream's genuine prefill family work did move forward in the window — `prompt_rows = 4096` already at
  `v1.1.9`, `cuda_exl3.zig:232` in 1.3.7 (#82's +5.2% on the fused stack, upstream), #85 pairing upstream
  in 1.3.7 — but those are one-time chunking/layout changes already inside both pins' baselines, not the
  per-row GEMV work the downstream patches attack.

**Verdict: confirmed, with the regression located precisely.** The performance existed in the 1.1.9-era
*recipe lineage* (downstream patches), was dropped at the recipe's 1.3.0 re-base — not removed by upstream
TensorFold 1.3.0 — and 1.3.0→1.3.7 was lateral because upstream neither had nor lost these kernels in that
window. The six chase PRs are the downstream authors independently re-creating that dropped lineage; the
chase re-imported it onto 1.3.7 and recovered +31%.

## H5 — the 2200 MHz clock cap did not mask the differences

The cap cannot explain the parity, because the same cap was in force when the chase took prefill from
1,305/1,301 to 1,708/1,706 tok/s (+30.9%/+31.1%) with no other hardware or configuration change — a
31% delta sails straight through a clock cap if the work per token actually shrinks, so a true
upstream-side gain of that size would have shown. Decode is a different regime (cap-bound differently, and
mostly kernel-launch/memory-latency bound at 8 streams), but the same logic applies in miniature: the
1.3.2-era decode items (#2044, #3249) and the chase's decode effects (#80's +1.7-2.3%) all measured at or
inside spread under the identical cap, which caps *absolute* tok/s, not *relative* comparisons between
stacks on the same run. The only thing the cap can plausibly hide is a gain small enough to be inside the
legs' ~±2-3% spread anyway — which is the H1 conclusion, not a masking effect. (`docs/tf137-perf.md`
"M0" also records that the cap was chosen for thermal safety and that a higher-cap retest remains the
largest untested absolute lever — orthogonal to this question.)

---

## Runbook — H2 ablations (user-run; the pair is live and nothing here restarts it without you)

All ranked knobs are environment-only: no rebuild. `start.sh:226` forwards any exported `TF_*` variable
that the recipe does not manage to **both** ranks (and to the worker), so one export per leg suffices.
`PROMPT_CACHE_GIB=12` is staged in `.env` pending the next restart — the next restart therefore changes
two things at once. Cold-prefill legs are unaffected by the prompt-cache budget, but to keep decode legs
comparable, either (a) accept 12 GiB as the new baseline from the first ablation leg on and note it in the
leg label, or (b) temporarily export `PROMPT_CACHE_GIB=5` for the ablation series. One knob per restart;
medians of 3 (`scripts/bench.py --label <leg>`); greedy `token_sha` must stay
`be6b87b2465d`/`ee8bd091ff17`/`46670d94e046` for the bit-equal knobs (INDEX_SPLIT, MOE_DIRECT,
CUDA_SCHED, WIDE_EXPERT_TILE all claim unchanged output).

```bash
# On the head (repo root), one leg each; restart between legs:
export TF_GLM_INDEX_SPLIT=32768      # leg h2-a1: prefill; rank-local indexer rows below 32K (changelog's own example)
export TF_GLM_MOE_DIRECT=1           # leg h2-a2: decode; bit-equal, watch 1/4/8-stream legs
export TF_CUDA_SCHED=blocking        # leg h2-a3: host core; decode legs + hottest acpitz
export TF_GLM_WIDE_EXPERT_TILE=1     # leg h2-a4: decode-window tile (distinct from PROMPT_WIDE)
./stop.sh && set -a && . ./.env && set +a && ./start.sh
scripts/bench.py --label h2-a1       # ...after smoke
```

Expected value, in order: a1 is the only prefill lever and the only one that could exceed noise; a2 is the
most likely decode mover (row-copy elimination in the EXL3 MoE path); a3 shows up in host-side latency and
thermals more than in solo tok/s; a4/a5 are cheap lottery tickets. `TF_GLM_PAIR_EXPERTS=1` is **not worth
a leg** on this checkpoint (the `cuda_forward_pair.zig:42-45` gate requires NVFP4 experts; it no-ops on
EXL3) — only relevant if an NVFP4 export of GLM-5.3-Flash is ever served. Runbook for that day: serve the
NVFP4 export, `export TF_GLM_PAIR_EXPERTS=1`, restart, bench prefill.

### Measured on the pair (2026-11-28, user-run legs, `docs/speed/bench-tf137-h2*.json`)

The legs ran as written, one knob per restart from `.env`, plus Leg 0 (`tf137-base12`, the
`PROMPT_CACHE_GIB=12` restart with no knob) and a combined all-four leg. Medians of 3; base12 first,
delta columns against it. The greedy `token_sha` contract stayed
`be6b87b2465d`/`ee8bd091ff17`/`46670d94e046` in every leg.

| Leg | Knob | 6.2K | 25K | dec 1 | dec 4 | dec 8 | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| base12 | none (12 GiB cache lands) | 1698 | 1694 | 41.9 | 74.2 | 92.7 | new baseline; parity with m5-on (1708/1706, 41.8/74.1/93.2) |
| h2-a1 | `INDEX_SPLIT=32768` | 1694 | 1686 | 41.7 | 74.0 | 92.3 | prefill −0.2/−0.5% — no effect; rejected |
| h2-a2 | `MOE_DIRECT=1` | 1700 | 1697 | 42.0 | 73.7 | 91.5 | decode −0.7% (4) / −1.3% (8), every 8-stream trial below baseline's min — small consistent negative; rejected |
| h2-a3 | `CUDA_SCHED=blocking` | 1693 | 1684 | 38.7 | 70.1 | 87.9 | decode −5.5 to −7.6% at every stream count — clear regression; rejected |
| h2-a4 | `WIDE_EXPERT_TILE=1` | 1700 | 1697 | 41.8 | 73.8 | 93.3 | parity everywhere (8-stream +0.6% inside spread) — no win; rejected |
| h2all | all four | 1690 | 1689 | 39.2 | 70.1 | 87.0 | repeats a3's regression exactly — blocking dominates; nothing stacks |

**H2 ablation verdict: zero winners — all four knobs stay off.** The findings close H2 empirically, in
line with its paper verdict: a1's rank-local indexer rows buy nothing here (at TP=2 the indexer exchange
is a small share of a prefill that the chase already optimised by +31%), a2's row-copy elimination reads
slightly *negative* at 4/8 streams on this config, a3 is a real decode regression on GLM's many-kernel
decode round (the changelog's own "about 2% slower on Inkling 2 Mini" warning scaled up; its benefit — a
freed CPU core — matters only when the head runs heavy non-server work beside the ranks, which this pair
does not), and a4 is parity. The one surviving curiosity is that `blocking`'s per-round wake cost shows
up as ~5-8% decode: if the head ever needs the core back (co-located builds, agents), the measured price
of `TF_CUDA_SCHED=blocking` is that number.

## Evidence index

- Engine clone (`~/Projects/Personal/tf137-port/tf`): `git show v1.3.7:CHANGELOG.md` (release sections);
  `git log --all --oneline -S"latent_mma"` (and `-S"glm_mm8_256s2"`, `-S"chunks_16_fp8_fused"`,
  `-S"TF_GLM_PROMPT_WIDE"`) — hits only in port commits; `git grep <sym> <tag> -- zig` at
  v1.1.9/v1.2.10/v1.3.0/v1.3.7; `git diff 81de26f6..b3366549 -- zig/kernels/cuda/common/mla.cuh
  zig/src/core/profile.zig`; `merge_sink` at `mla.cuh:536` (b3366549); `chunks_wide` template signature
  `81de26f6:mla.cuh:47`; `error.Fp8OnPages` at `b3366549:cuda_latent.zig:101,130`; PAIR_EXPERTS gate
  `tf137-ported:cuda_forward_pair.zig:42-45`; MOE_DIRECT `cuda_forward.zig:51,118`; DSCORES default-on
  `cuda_forward.zig:112`; INDEX_SPLIT `environment.zig:353`; CUDA_SCHED `environment.zig:75`.
- Recipe repo: `git show 80681fa --name-status -- patches/engine` (113 deletions incl. 0041/0005/0007/0009);
  `.env` header comment (patch-era switches retired); `config.sh:291,298-305`; `start.sh:191-226`
  (PASS_ENV forwarding).
- Measured record: `docs/tf137-port.md` (patch table, clean-apply verification, parity legs, PR triage),
  `docs/tf137-perf.md` (chase legs m1–m5, claimed gains, conflict surface).
