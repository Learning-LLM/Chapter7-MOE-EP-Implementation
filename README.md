# Chapter 7 — Expert parallelism

Chapter 6 made MoE work with tensor, sequence and pipeline parallelism, but
every rank still held **every expert** and ran every expert on every token.
This chapter adds **expert parallelism (EP)**: each MoE layer's experts are
split across GPUs, and each token is sent with an **all-to-all** to the GPU
that holds the expert it was routed to. That is what actually reduces expert
memory and compute per GPU.

The design follows Megatron-LM's `MoEAlltoAllTokenDispatcher`. For a complete
walk-through of how Megatron does it — who holds which weights, every row that
moves in the forward and backward pass, the gradient sync, the RNG streams and
the CUDA-graph constraints — read
**[Megatron — MoE implementation](Megatron-MOE-Implementation.md)** first.
This README refers to its sections throughout.

## Contents

- [The phases](#the-phases)
- [Phase 1 — Process groups and configuration](#phase-1--process-groups-and-configuration)
  - [Example A: 8 GPUs, TP = 2, PP = 2 (no expert parallelism)](#example-a-8-gpus-tp--2-pp--2-no-expert-parallelism)
  - [Example B: 8 GPUs, TP = 2, PP = 2, EP = 2](#example-b-8-gpus-tp--2-pp--2-ep--2)
  - [Example C: 8 GPUs, TP = 2, PP = 1, EP = 2](#example-c-8-gpus-tp--2-pp--1-ep--2)
  - [Group members in each example](#group-members-in-each-example)
- [Phase 2 — Communication primitives](#phase-2--communication-primitives)
  - [The whole flow, on an example](#the-whole-flow-on-an-example)
  - [The all-gather / reduce-scatter pair](#the-all-gather--reduce-scatter-pair)
  - [Failing loudly instead of hanging](#failing-loudly-instead-of-hanging)
  - [Checking it yourself](#checking-it-yourself)
- [Phase 3 — Experts and RNG](#phase-3--experts-and-rng)
  - [1. Local experts, initialized as if EP = 1](#1-local-experts-initialized-as-if-ep--1)
  - [2. No TP communication inside the experts](#2-no-tp-communication-inside-the-experts)
  - [3. The probability goes inside the expert](#3-the-probability-goes-inside-the-expert)
  - [4. Tags](#4-tags)
  - [Checking it yourself](#checking-it-yourself-1)
- [Phase 4 — Router under sequence parallelism](#phase-4--router-under-sequence-parallelism)
  - [The aux loss](#the-aux-loss)
  - [The z-loss](#the-z-loss)
  - [The router weight's gradient](#the-router-weights-gradient)
  - [Compiled routing](#compiled-routing)
  - [Checking it yourself](#checking-it-yourself-2)
- [Phase 5 — The all-to-all token dispatcher](#phase-5--the-all-to-all-token-dispatcher)
  - [The layer](#the-layer)
  - [One host sync per layer](#one-host-sync-per-layer)
  - [The details](#the-details)
  - [What an expert's gradient now means](#what-an-experts-gradient-now-means)
- [Phase 6 — Gradient sync](#phase-6--gradient-sync)
  - [Which group, and what to divide by](#which-group-and-what-to-divide-by)
  - [In each impl](#in-each-impl)
  - [Not yet](#not-yet)
  - [Checking it yourself](#checking-it-yourself-3)
- [Phase 7 — Global gradient norm and clipping](#phase-7--global-gradient-norm-and-clipping)
  - [Counting every gradient exactly once](#counting-every-gradient-exactly-once)
  - [A bug this found: the row-parallel bias under SP](#a-bug-this-found-the-row-parallel-bias-under-sp)
  - [Checking it yourself](#checking-it-yourself-4)
- [Phase 8 — Verification, checkpointing and logging](#phase-8--verification-checkpointing-and-logging)
  - [Where each parameter lives, and the consistency check](#where-each-parameter-lives-and-the-consistency-check)
  - [Checkpoints: one file per distinct shard](#checkpoints-one-file-per-distinct-shard)
  - [Logging](#logging)
  - [Checking it yourself](#checking-it-yourself-5)
- [Phase 9 — End-to-end runs](#phase-9--end-to-end-runs)
  - [How it was verified](#how-it-was-verified)
  - [Findings](#findings)
- [Phase 10 — Drop-and-pad and CUDA graphs](#phase-10--drop-and-pad-and-cuda-graphs)
  - [Capacity, dropping and padding](#capacity-dropping-and-padding)
  - [The dispatcher with every size constant](#the-dispatcher-with-every-size-constant)
  - [`--cuda-graph`](#--cuda-graph)
  - [Checking it yourself](#checking-it-yourself-6)
  - [End to end](#end-to-end)
- [Background: chapter 6](#background-chapter-6)
  - [Optimizations](#optimizations)
  - [What changed vs. chapter 5](#what-changed-vs-chapter-5)
  - [Part 1 — The problem: MoE and sequence parallelism disagree](#part-1--the-problem-moe-and-sequence-parallelism-disagree)
  - [Part 2 — The fix: the all-gather dispatcher](#part-2--the-fix-the-all-gather-dispatcher)
  - [Part 3 — A forward pass, in shapes](#part-3--a-forward-pass-in-shapes)
  - [Part 4 — Getting the backward pass right](#part-4--getting-the-backward-pass-right)
  - [Part 5 — Why it does not deadlock](#part-5--why-it-does-not-deadlock)
  - [Part 6 — Grouped GEMM: the expert loop becomes two kernels](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)
    - [The problem, from a trace](#the-problem-from-a-trace)
    - [The fix](#the-fix)
    - [A worked example: one forward pass through the bank](#a-worked-example-one-forward-pass-through-the-bank)
    - [Five details that are easy to get wrong](#five-details-that-are-easy-to-get-wrong)
    - [Checking it](#checking-it)
  - [Part 7 — How to run](#part-7--how-to-run)
    - [MoE + tensor + sequence parallelism (the new path)](#moe--tensor--sequence-parallelism-the-new-path)
    - [The fastest configuration](#the-fastest-configuration)
    - [On the cluster](#on-the-cluster)
  - [Where this led](#where-this-led)

---

## The phases

Expert parallelism touches far more than the MoE layer. Once two ranks that
are data-parallel replicas hold *different* experts, every piece of code that
assumed "all DP replicas are identical" has to change: the gradient sync, the
gradient-norm clipping, the startup consistency check and checkpointing. The
work is split into phases that each end in something testable.

| Phase | What it adds | Status |
| --- | --- | --- |
| [1](#phase-1--process-groups-and-configuration) | Process groups for EP, configuration and CLI flags | ✅ done |
| [2](#phase-2--communication-primitives) | Communication primitives: all-to-all, uneven all-gather / reduce-scatter | ✅ done |
| [3](#phase-3--experts-and-rng) | Experts and RNG: local experts only, dispatcher-owned communication, EP-invariant init | ✅ done |
| [4](#phase-4--router-under-sequence-parallelism) | Router under sequence parallelism: aux / z-loss on a sequence shard | ✅ done |
| [5](#phase-5--the-all-to-all-token-dispatcher) | The all-to-all token dispatcher, wired into the MoE layer | ✅ done |
| [6](#phase-6--gradient-sync) | Gradient sync: expert gradients over the expert-data-parallel group | ✅ done |
| [7](#phase-7--global-gradient-norm-and-clipping) | Global gradient norm and clipping | ✅ done |
| [8](#phase-8--verification-checkpointing-and-logging) | Startup verification, checkpointing and logging | ✅ done |
| [9](#phase-9--end-to-end-runs) | End-to-end runs: loss-curve equivalence, pipeline + EP | ✅ done |
| [10](#phase-10--drop-and-pad-and-cuda-graphs) | Drop-and-pad (fixed expert capacity) and CUDA graphs | ✅ done |

Three design decisions apply throughout:

* **Router probabilities are applied inside the expert**, before `fc2`, as in
  Megatron. They travel through the all-to-all with the tokens. Because a bias
  added after the probability would not be scaled, the all-to-all path's
  experts have no `fc2` bias (`--moe-expert-fc2-bias` defaults to off there).
* **Expert initialization does not depend on EP.** Every rank generates the
  full expert bank exactly as chapter 6 does and keeps its own slice, so a run
  with EP = 4 starts from bit-identical weights to EP = 1 and their loss curves
  can be compared directly. (Megatron instead seeds a separate expert RNG
  stream per EP rank; see [section 9](Megatron-MOE-Implementation.md#9-rng-streams)
  of the Megatron doc.)
* **Expert parallelism needs bf16** (or `--no-amp`): fp16's `GradScaler`
  decides per rank whether to skip a step, and ranks holding different experts
  could disagree.

---

## Phase 1 — Process groups and configuration

Expert parallelism is carved out of data parallelism: no GPUs are added, the
DP index is split in two.

```
DP   = world / (TP · PP)            rank = pp · (DP · TP) + dp · TP + tp
EDP  = DP / EP                      dp   = edp · EP + ep
```

All examples use 8 GPUs and a 4-layer model in which every layer is MoE with 8
experts, E0–E7.

### Example A: 8 GPUs, TP = 2, PP = 2 (no expert parallelism)

`--tensor-model-parallel-size 2 --pipeline-model-parallel-size 2`

| Rank | tp | pp | dp | ep | edp | Layers | Experts | Data shard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | embedding, L0–L1 | E0–E7 | 0 |
| 1 | 1 | 0 | 0 | 0 | 0 | embedding, L0–L1 | E0–E7 | 0 |
| 2 | 0 | 0 | 1 | 0 | 1 | embedding, L0–L1 | E0–E7 | 1 |
| 3 | 1 | 0 | 1 | 0 | 1 | embedding, L0–L1 | E0–E7 | 1 |
| 4 | 0 | 1 | 0 | 0 | 0 | L2–L3, head | E0–E7 | 0 |
| 5 | 1 | 1 | 0 | 0 | 0 | L2–L3, head | E0–E7 | 0 |
| 6 | 0 | 1 | 1 | 0 | 1 | L2–L3, head | E0–E7 | 1 |
| 7 | 1 | 1 | 1 | 0 | 1 | L2–L3, head | E0–E7 | 1 |

### Example B: 8 GPUs, TP = 2, PP = 2, EP = 2

Example A plus `--expert-model-parallel-size 2 --moe-token-dispatcher-type alltoall --sequence-parallel`

| Rank | tp | pp | dp | ep | edp | Layers | Experts | Data shard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | embedding, L0–L1 | E0–E3 | 0 |
| 1 | 1 | 0 | 0 | 0 | 0 | embedding, L0–L1 | E0–E3 | 0 |
| 2 | 0 | 0 | 1 | 1 | 0 | embedding, L0–L1 | E4–E7 | 1 |
| 3 | 1 | 0 | 1 | 1 | 0 | embedding, L0–L1 | E4–E7 | 1 |
| 4 | 0 | 1 | 0 | 0 | 0 | L2–L3, head | E0–E3 | 0 |
| 5 | 1 | 1 | 0 | 0 | 0 | L2–L3, head | E0–E3 | 0 |
| 6 | 0 | 1 | 1 | 1 | 0 | L2–L3, head | E4–E7 | 1 |
| 7 | 1 | 1 | 1 | 1 | 0 | L2–L3, head | E4–E7 | 1 |

### Example C: 8 GPUs, TP = 2, PP = 1, EP = 2

`--tensor-model-parallel-size 2 --expert-model-parallel-size 2 --moe-token-dispatcher-type alltoall --sequence-parallel`

| Rank | tp | pp | dp | ep | edp | Layers | Experts | Data shard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 | all | E0–E3 | 0 |
| 1 | 1 | 0 | 0 | 0 | 0 | all | E0–E3 | 0 |
| 2 | 0 | 0 | 1 | 1 | 0 | all | E4–E7 | 1 |
| 3 | 1 | 0 | 1 | 1 | 0 | all | E4–E7 | 1 |
| 4 | 0 | 0 | 2 | 0 | 1 | all | E0–E3 | 2 |
| 5 | 1 | 0 | 2 | 0 | 1 | all | E0–E3 | 2 |
| 6 | 0 | 0 | 3 | 1 | 1 | all | E4–E7 | 3 |
| 7 | 1 | 0 | 3 | 1 | 1 | all | E4–E7 | 3 |

What each group and index in
[`model/parallel_state.py`](model/parallel_state.py) means, with its value on
rank 0 of this example:

| Global | Intuition: "the ranks that…" | Same data? | Same weights? | What it's used for | When | Rank 0's value |
| --- | --- | --- | --- | --- | --- | --- |
| `_TENSOR_MODEL_PARALLEL_GROUP` (TP) | …split every weight matrix of one layer into halves | Yes: one data shard (each holds half its sequence under SP) | No: different halves of the same weights | Finishing each other's matmuls; in MoE layers, all-gathering the tokens that came through the all-to-all so both expert halves see them | Every layer | `[0, 1]` |
| `_DATA_PARALLEL_GROUP` (DP) | …hold the **same dense weights** | No: one shard each | Yes for dense weights; experts may differ | **All-reducing dense grads**, then dividing by DP | Once per step | `[0, 2, 4, 6]` |
| `_PIPELINE_MODEL_PARALLEL_GROUP` (PP) | …hold **different layers** of one model replica | Yes | No: different layers | Sending activations forward and their grads backward | Every micro-batch | `[0]` (PP = 1) |
| `_MODEL_PARALLEL_GROUP` (TP × PP) | …together hold **one full copy of the dense model** | Yes: one data shard | No: each has a different half or stage | Summing the dense part of the grad norm | Once per step | `[0, 1]` |
| `_EXPERT_MODEL_PARALLEL_GROUP` (EP) | …hold **different experts** at the same TP half, and swap tokens so each token reaches its expert | No: each brings its own shard | No: different experts | The token **all-to-all** | Every MoE layer, forward and backward | `[0, 2]` |
| `_EXPERT_DATA_PARALLEL_GROUP` (EDP) | …hold the **same experts** (same slice, same half) in different islands | No: each island serves different shards | Yes: identical expert weights | **All-reducing expert grads**, then dividing by DP | Once per step | `[0, 4]` |
| `_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP` (TP × EP) | …together hold **one full copy of all experts** in a layer (an "island") | No: the island pools EP shards (0 and 1 here) | No: different experts and halves | All-gathering **per-expert token counts**, so everyone knows the all-to-all split sizes | Every MoE layer | `[0, 1, 2, 3]` |
| `_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP` (TP × EP × PP) | …together hold **one full copy of all experts in all layers** | No: same pooled shards as the island | No | Summing the expert part of the grad norm | Once per step | `[0, 1, 2, 3]` (equals TP × EP because PP = 1) |
| `_EXPERT_MODEL_PARALLEL_WORLD_SIZE` | How many slices the experts are cut into (= EP) | — | — | Local experts per rank = E / EP, and the all-to-all size | — | `2` |
| `_EXPERT_MODEL_PARALLEL_RANK` (`ep`) | **Which experts I hold**: experts `ep·E/EP … (ep+1)·E/EP − 1` | — | — | Picking my expert slice at init; routing tokens to the right rank | — | `0`, so E0–E3 |
| `_EXPERT_DATA_PARALLEL_WORLD_SIZE` | How many copies of each expert slice exist (= DP / EP) | — | — | Size of the expert grad all-reduce (the divisor is still DP) | — | `2` |
| `_EXPERT_DATA_PARALLEL_RANK` (`edp`) | **Which island I'm in**, i.e. which copy of the experts I am | — | — | Telling identical expert copies apart; `dp = edp·EP + ep` | — | `0`, so island A (ranks 0–3) |

### Group members in each example

| Group | Example A | Example B | Example C |
| --- | --- | --- | --- |
| TP | `[0,1] [2,3] [4,5] [6,7]` | `[0,1] [2,3] [4,5] [6,7]` | `[0,1] [2,3] [4,5] [6,7]` |
| DP | `[0,2] [1,3] [4,6] [5,7]` | `[0,2] [1,3] [4,6] [5,7]` | `[0,2,4,6] [1,3,5,7]` |
| PP | `[0,4] [1,5] [2,6] [3,7]` | `[0,4] [1,5] [2,6] [3,7]` | `[0] [1] … [7]` |
| MP | `[0,1,4,5] [2,3,6,7]` | `[0,1,4,5] [2,3,6,7]` | `[0,1] [2,3] [4,5] [6,7]` |
| EP | `[0] [1] … [7]` | `[0,2] [1,3] [4,6] [5,7]` | `[0,2] [1,3] [4,6] [5,7]` |
| EDP | `[0,2] [1,3] [4,6] [5,7]` | `[0] [1] … [7]` | `[0,4] [1,5] [2,6] [3,7]` |
| TP × EP | `[0,1] [2,3] [4,5] [6,7]` | `[0,1,2,3] [4,5,6,7]` | `[0,1,2,3] [4,5,6,7]` |
| TP × EP × PP | `[0,1,4,5] [2,3,6,7]` | `[0,1,2,3,4,5,6,7]` | `[0,1,2,3] [4,5,6,7]` |


---

## Phase 2 — Communication primitives

The all-to-all dispatcher ([phase 5](#phase-5--the-all-to-all-token-dispatcher)) moves tokens with three collectives whose
sizes change every step, because they depend on the routing. Chapter 6 only had
equal-sized sequence collectives. This phase adds the three uneven ones to
[`model/mappings.py`](model/mappings.py), each as an autograd function, and
nothing calls them yet.

| Function | Forward | Backward | Used by the dispatcher for |
| --- | --- | --- | --- |
| `all_to_all(group, x, output_split_sizes, input_split_sizes)` | rank *i* sends `input_split_sizes[j]` rows to rank *j* and receives `output_split_sizes[j]` rows from it | the same all-to-all with the two lists **swapped** | tokens to their expert's EP rank and back |
| `gather_along_first_dim(x, group, output_split_sizes)` | concatenate every rank's rows; rank *j* contributes `output_split_sizes[j]` | reduce-scatter with the same sizes | giving both TP halves of an expert all of its tokens |
| `reduce_scatter_along_first_dim(x, group, input_split_sizes)` | sum across ranks, rank *j* keeps rows of size `input_split_sizes[j]` | all-gather with the same sizes | summing the two TP halves' partial `fc2` outputs |

Leave the sizes out and you get the equal-split version. With a group of size 1
each function returns its input unchanged, so EP = 1 or TP = 1 costs nothing.
These are the same as Megatron's `all_to_all`, `gather_from_sequence_parallel_region(..., output_split_sizes=...)`
and `reduce_scatter_to_sequence_parallel_region(..., input_split_sizes=...)`.

### The whole flow, on an example

This walks one MoE layer through the dispatcher [phase 5](#phase-5--the-all-to-all-token-dispatcher) will build (Megatron's
`MoEAlltoAllTokenDispatcher`), to show where each primitive is used and where
its split sizes come from.

**Layout.** 4 GPUs, TP = 2, EP = 2, PP = 1, so DP = 2 and EDP = 1. There are 4
experts: ep0 holds E0 and E1, ep1 holds E2 and E3, and each TP rank holds half
of every local expert's FFN columns. Hidden size `H = 1024`, FFN size
`F = 4096`, micro-batch 1, sequence length 12, top-1 routing (with top-k, each
rank sends `T·k` rows instead of `T`; nothing else changes).

| Rank | tp | ep | Experts | EP group (all-to-all) | TP group (all-gather, reduce-scatter) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | E0, E1 (columns 0–2047) | `[0, 2]` | `[0, 1]` |
| 1 | 1 | 0 | E0, E1 (columns 2048–4095) | `[1, 3]` | `[0, 1]` |
| 2 | 0 | 1 | E2, E3 (columns 0–2047) | `[0, 2]` | `[2, 3]` |
| 3 | 1 | 1 | E2, E3 (columns 2048–4095) | `[1, 3]` | `[2, 3]` |

An all-to-all only ever connects ranks with the **same tp index**. Rank 0 swaps
tokens with rank 2, rank 1 with rank 3.

#### Step 1: route (no communication)

Under sequence parallelism each rank holds half its DP shard's sequence:
`[S/TP, B, H] = [6, 1, 1024]`, flattened to `[6, 1024]`. The router runs on
those 6 tokens and produces `probs` and `routing_map`, both `[6, 4]`. Counting
`routing_map` per expert gives `num_local_tokens_per_expert`, shape `[4]`:

| Rank | E0 | E1 | E2 | E3 | `input_splits` = [to ep0, to ep1] = [E0+E1, E2+E3] |
| --- | --- | --- | --- | --- | --- |
| 0 | 2 | 1 | 2 | 1 | `[3, 3]` |
| 1 | 2 | 0 | 2 | 2 | `[2, 4]` |
| 2 | 0 | 2 | 1 | 3 | `[2, 4]` |
| 3 | 3 | 1 | 0 | 2 | `[4, 2]` |

`input_splits` is known locally: it's just my counts summed per EP rank.

#### Step 2: exchange the counts (all-gather over TP × EP)

The number of rows I **receive** is other ranks' send counts, which I can't
know without asking. So every rank all-gathers its `[4]` count vector over the
TP × EP group `[0, 1, 2, 3]`. Every rank now holds the whole table above,
`[EP·TP, E] = [4, 4]`. Each rank keeps only the columns of its own experts,
reshaped as `num_global_tokens_per_local_expert[tp, source ep, local expert]`.
On the ep0 ranks (columns E0 and E1):

| Who sent them | E0 | E1 | Row sum |
| --- | --- | --- | --- |
| tp0, from ep0 (rank 0) | 2 | 1 | 3 |
| tp0, from ep1 (rank 2) | 0 | 2 | 2 |
| tp1, from ep0 (rank 1) | 2 | 0 | 2 |
| tp1, from ep1 (rank 3) | 3 | 1 | 4 |

Three things are read off this table:

* `output_splits` = the row sums for **my** tp index, i.e. what my all-to-all
  receives from [ep0, ep1]. Rank 0: `[3, 2]`. Rank 1: `[2, 4]`.
* `output_splits_tp` = the total per tp index, i.e. what each TP rank got from
  its all-to-all: `[3+2, 2+4] = [5, 6]`. Identical on ranks 0 and 1.
* tokens per local expert = column sums: E0 gets `2+0+2+3 = 7`, E1 gets
  `1+2+0+1 = 4`.

All the split sizes, on every rank:

1. `input_splits`: how many of my tokens I send to each EP rank (rank *j* holds the experts they were routed to).
2. `output_splits`: how many tokens I receive from each EP rank for my experts.
3. `output_splits_tp`: how many tokens each rank in my TP pair received from its all-to-all, i.e. the size of each piece the TP all-gather glues together.

| Rank | `input_splits` | `output_splits` | `output_splits_tp` | Tokens per local expert |
| --- | --- | --- | --- | --- |
| 0 | `[3, 3]` | `[3, 2]` | `[5, 6]` | E0: 7, E1: 4 |
| 1 | `[2, 4]` | `[2, 4]` | `[5, 6]` | E0: 7, E1: 4 |
| 2 | `[2, 4]` | `[3, 4]` | `[7, 6]` | E2: 5, E3: 8 |
| 3 | `[4, 2]` | `[4, 2]` | `[7, 6]` | E2: 5, E3: 8 |

The lists are consistent by construction, because every rank derives them from
the same gathered table. Rank 0 sends rank 2 `input_splits[1] = 3` rows, and
rank 2 expects `output_splits[0] = 3` from rank 0. Collectives need Python
lists, so this is where the dispatcher syncs with the host, once per layer.
[Phase 10](#phase-10--drop-and-pad-and-cuda-graphs) removes that sync.

#### Step 3: permutation 1 (no communication)

Sort the 6 rows by global expert so each destination's rows are contiguous.
On rank 0, `[6, 1024]` becomes `E0 E0 E1 | E2 E2 E3`: the first 3 rows go to
ep0, the last 3 to ep1. The probabilities are permuted the same way, `[6]`.

#### Step 4: all-to-all over EP (`all_to_all`)

```python
x = all_to_all(ep_group, x, output_split_sizes=output_splits, input_split_sizes=input_splits)
```

The pair (rank 0, rank 2):

```
              rows sent                        input_splits
rank 0:       E0 E0 E1      | E2 E2 E3          [3, 3]
rank 2:       E1 E1         | E2 E3 E3 E3       [2, 4]

              from ep0      | from ep1          output_splits    shape
rank 0:       E0 E0 E1      | E1 E1              [3, 2]          [5, 1024]
rank 2:       E2 E2 E3      | E2 E3 E3 E3        [3, 4]          [7, 1024]
```

Ranks 1 and 3 do the same in parallel and end with `[6, 1024]` each. Every
rank sends and receives full-width `H = 1024` rows, because a token can't be
split. The probabilities go through a second `all_to_all` with the same
sizes, `[6] → [5]` on rank 0.

#### Step 5: all-gather over TP (`gather_along_first_dim`)

Rank 0 holds the left half of E0 and E1's columns and rank 1 the right half,
but each received different tokens. Both halves need all 11.

```python
x = gather_along_first_dim(x, tp_group, output_split_sizes=output_splits_tp)  # [5, 6]
```

Ranks 0 and 1 both end with the same `[11, 1024]` (rank 0's 5 rows, then rank
1's 6), and ranks 2 and 3 with `[13, 1024]`. This is the uneven all-gather.
Rank 0 contributes 5 rows and rank 1 contributes 6.

#### Step 6: permutation 2 (no communication)

The 11 rows are in chunks ordered by (tp, source ep, local expert):

```
(tp0,ep0)  (tp0,ep1)  (tp1,ep0)  (tp1,ep1)
E0 E0 E1 | E1 E1    | E0 E0    | E0 E0 E0 E1        chunk sizes [2,1, 0,2, 2,0, 3,1]
```

The grouped GEMM needs each expert's rows contiguous, so the chunks are
reordered to `E0 ×7 | E1 ×4` (`sort_chunks_by_idxs` in Megatron).

#### Step 7: experts (no communication)

On rank 0, for each local expert: `fc1` is `[1024, 2048]` (its half of the
columns), giving `[11, 2048]`. Then the activation, then multiplication by the
router probability, then `fc2` `[2048, 1024]`, giving `[11, 1024]`. That output
is a **partial sum**: rank 0 only summed over FFN columns 0–2047, rank 1 over
2048–4095. Unlike chapter 6's experts, these don't all-reduce: step 9 does the
sum.

#### Step 8: undo permutation 2 (no communication)

Put the 11 rows back in (tp, source ep) chunk order, so the rows that came from
tp0 are first again.

#### Step 9: reduce-scatter over TP (`reduce_scatter_along_first_dim`)

```python
y = reduce_scatter_along_first_dim(y, tp_group, input_split_sizes=output_splits_tp)  # [5, 6]
```

This adds the two partial `fc2` outputs, then hands each rank back only the
rows its own all-to-all received. Rank 0 gets `[5, 1024]` and rank 1 gets
`[6, 1024]`. These sizes are the same `output_splits_tp` as in step 5.

#### Step 10: all-to-all back over EP (`all_to_all`)

```python
y = all_to_all(ep_group, y, output_split_sizes=input_splits, input_split_sizes=output_splits)
```

The same lists as step 4, swapped. Rank 0 sends `[3, 2]` (3 to itself, 2 back
to rank 2) and receives `[3, 3]`, so it has its original 6 rows, `[6, 1024]`.

#### Step 11: undo permutation 1 (no communication)

Scatter the rows back to their original token positions (summing the k copies
under top-k), and reshape to `[6, 1, 1024]`. The output is already a sequence
shard, so unlike the all-gather dispatcher no final scatter is needed.

#### Summary

| Step | Operation | Group | Split sizes passed | Rows on ranks 0 / 1 / 2 / 3 | Backward |
| --- | --- | --- | --- | --- | --- |
| 2 | count all-gather | TP × EP | (equal, `[4]` each) | — | none (integers) |
| 4 | `all_to_all` | EP | out `output_splits`, in `input_splits` | 6 → 5 / 6 / 7 / 6 | `all_to_all` with the lists swapped |
| 5 | `gather_along_first_dim` | TP | `output_splits_tp` | → 11 / 11 / 13 / 13 | `reduce_scatter_along_first_dim`, same sizes |
| 7 | experts | — | — | 11 / 11 / 13 / 13 | — |
| 9 | `reduce_scatter_along_first_dim` | TP | `output_splits_tp` | → 5 / 6 / 7 / 6 | `gather_along_first_dim`, same sizes |
| 10 | `all_to_all` | EP | out `input_splits`, in `output_splits` | → 6 / 6 / 6 / 6 | `all_to_all` with the lists swapped |

The backward pass runs this table bottom to top, with each step replaced by
its backward. Step 10's backward sends the output gradients to the expert
ranks using step 4's sizes. Step 9's backward all-gathers them across the TP
pair. Step 5's backward is a reduce-scatter that sums the two TP halves'
partial input gradients (`fc1` is column-parallel). Step 4's backward returns
each gradient to the rank that sent the token.

The all-to-all backward is the forward with the two lists swapped:

```python
@staticmethod
def backward(ctx, grad_output):
    # Every row goes back where it came from: same exchange, sizes swapped.
    grad_input = _AllToAll.apply(
        ctx.group, grad_output, ctx.input_split_sizes, ctx.output_split_sizes
    )
    return None, grad_input, None, None
```

`_AllToAll.apply` is called rather than the raw collective, so a double
backward would also be correct.

### The all-gather / reduce-scatter pair

They are each other's transpose. Megatron's dispatcher relies on one property:
after the TP all-gather, both TP halves of an expert compute a *partial*
gradient for the same input tokens (`fc1` is column-parallel). The reduce-scatter
in the all-gather's backward is what sums those partials, and it hands each
rank only its own tokens' sum. So, unlike chapter 6's experts, the experts in
[phase 3](#phase-3--experts-and-rng) must **not** all-reduce their own input gradient, or it would be counted
twice. The same holds for the router-probability gradient, which also comes back
through this reduce-scatter.

### Failing loudly instead of hanging

A wrong split size in a collective usually hangs NCCL or corrupts memory
instead of raising an error. Every function checks its sizes locally before
posting anything and raises `ValueError` in these cases:

* the list does not have one entry per rank, or an entry is negative;
* the send sizes do not add up to the rows (all-to-all, reduce-scatter);
* this rank's own entry is not its row count (all-gather);
* an all-to-all sends this rank a different number of rows than it expects
  to receive from itself.

Only this rank's own information can be checked here. A disagreement *between*
ranks, for example ep0 expecting 3 rows that ep1 only sends 2 of, can't be
caught without another collective, so [phase 5](#phase-5--the-all-to-all-token-dispatcher) has to make it impossible by
construction: every rank derives its sizes from the same gathered count table.

### Checking it yourself

[`tools/check_comm_primitives.py`](tools/check_comm_primitives.py) runs each
function on the world, EP and TP groups, and compares the forward and backward
against a reference built by gathering everything to every rank with
`all_gather_object` and slicing on the CPU. It covers three split tables (uneven,
one rank sending nothing, equal), fp32 and bf16, and 2-D and 1-D tensors. All
values are small integers, so the reductions are exact in bf16 too. It also runs
the dispatcher's sequence shape end to end. The test is all-to-all over EP,
all-gather over TP, reduce-scatter over TP, then all-to-all back, and the result
must be exactly `TP · x` with input gradient `TP · grad`. Finally it checks that
four malformed size lists raise before any collective is posted.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_comm_primitives \
    --tensor-model-parallel-size 2 --expert-model-parallel-size 2
```

```
backend=nccl world=4 tp=2 ep=2

[ok] all-to-all     group=world(4) uneven      float32  2-D
...
[ok] all-gather     group=tp(2) uneven      float32  2-D
[ok] reduce-scatter group=tp(2) uneven      float32  2-D
...
[ok] round trip     ep(2) x tp(2) uneven      float32
[ok] round trip     ep(2) x tp(2) silent-rank bfloat16
[ok] rejects bad sizes: send sizes do not sum to the rows
[ok] rejects bad sizes: wrong number of sizes
[ok] rejects bad sizes: my share does not match my rows
[ok] rejects bad sizes: sizes do not sum to the rows

PASS
```

116 checks pass on 4 H100s at TP2 × EP2, and so does every check for EP4 and
EP2 (TP = 1). To confirm the tool can fail, two deliberately broken backwards
were patched in. An all-to-all backward that does not swap the sizes is
rejected by the size checks. An all-gather backward that slices its own rows
instead of reduce-scattering fails all 40 checks that depend on it.

Without GPUs the tool falls back to `gloo` on CPU. Gloo has no reduce-scatter
and no uneven all-gather, so only the all-to-all and bad-size checks run there.
The rest are reported as skipped.

## Phase 3 — Experts and RNG

This phase changes the experts in
[`model/moe/experts.py`](model/moe/experts.py) so the all-to-all dispatcher
([phase 5](#phase-5--the-all-to-all-token-dispatcher)) can drive them. The `MoELayer` still refuses
`--moe-token-dispatcher-type alltoall`, so training runs exactly as before. With
the default all-gather dispatcher, the model is bit-identical to the [phase 2](#phase-2--communication-primitives)
commit: same weights, outputs and gradients, for both expert implementations.

| | All-gather dispatcher (chapter 6) | All-to-all dispatcher |
| --- | --- | --- |
| Experts on each rank | all `E` | `E / EP`: experts `ep·E/EP … (ep+1)·E/EP − 1` |
| TP communication | the experts' own: `fc1` all-reduces its input gradient, `fc2` all-reduces its output | none (`explicit_expert_comm`); the dispatcher's all-gather / reduce-scatter over TP does both |
| Router probability | applied at combine, after the expert | applied inside the expert: `fc2(act(fc1(x)) · p)` |
| `fc2` bias | yes | no |

### 1. Local experts, initialized as if EP = 1

Megatron initializes the local experts under a separate RNG stream seeded
`seed + 1024 + 100·ep + tp`, so its expert weights depend on EP. Here every rank
instead builds all `E` experts in order, exactly as chapter 6 does, and keeps
its own `E / EP`:

```python
def _build_local_experts(config, local):
    kept = []
    for i in range(config.num_moe_experts):
        expert = ExpertMLP(config)
        if i in local:
            kept.append(expert)
    return kept
```

Every rank therefore consumes the RNG streams exactly as an EP = 1 run does.
That has two consequences. Rank `ep` holds bit-for-bit the experts EP = 1 would
have in positions `ep·E/EP …`. And every parameter built *after* the experts
(the next attention block, the next LayerNorm, ...) is unchanged too. Only one
non-local expert is alive at a time, so the extra memory is one expert, briefly.

**A trap.** The all-to-all experts have no `fc2` bias, but each
`RowParallelLinear` bias is drawn from the *default* stream, which every later
replicated parameter also uses. Skipping the draw would shift all of them. So
`ExpertMLP` always builds the bias and then drops it:

```python
if not config.moe_expert_fc2_bias:
    # Drawn above and then dropped: the bias comes from the default
    # stream, and skipping the draw would shift every parameter built
    # after it.
    self.fc2.register_parameter("bias", None)
```

Megatron's expert stream is still added to the tracker, as
`expert_parallel_rng()` in [`model/random.py`](model/random.py). It is the right
stream for any randomness *inside* the experts at run time, for example expert
dropout, which this code doesn't have. Its draws differ across EP and TP ranks
and agree across EDP replicas, which hold the same experts.

### 2. No TP communication inside the experts

Chapter 6's experts are TP-sharded like the dense MLP: `fc1` is column-parallel
and all-reduces its input gradient, `fc2` is row-parallel and all-reduces its
output. With the all-to-all dispatcher, the TP all-gather before the experts
and the reduce-scatter after them already do both jobs ([phase 2](#phase-2--communication-primitives)). The
reduce-scatter in the all-gather's backward sums the input gradients, and the
reduce-scatter itself sums the outputs. If the experts kept their own
collectives, both would be counted twice. `ColumnParallelLinear` and
`RowParallelLinear` gain an `explicit_expert_comm` flag (Megatron's name) that
skips their collectives, and `GroupedExperts` skips its two bank-wide ones.
`fc2` then returns a *partial* sum, to which a bias can't be added without
counting it `tp` times, so a layer with explicit communication refuses to run
with a bias.

### 3. The probability goes inside the expert

As in Megatron, the experts take `permuted_probs` and scale `fc2`'s input:

```python
def _apply_probs(h, probs):
    if probs is None:
        return h
    return (h * probs.unsqueeze(-1)).to(h.dtype)
```

The product is formed in fp32 and cast back, so `fc2` still runs in bf16. This
is why the probabilities travel through the all-to-all with the tokens. It is
also why there is no `fc2` bias: `p · fc2(h)` and `fc2(p · h)` are only equal
without one. Megatron does allow an expert bias when expert TP = 1, adding it
as `bias · p` after `fc2`. This code keeps the simpler rule.

### 4. Tags

Every expert parameter is tagged `allreduce = False`, Megatron's marker, so the
gradient sync ([phase 6](#phase-6--gradient-sync)), the gradient norm ([phase 7](#phase-7--global-gradient-norm-and-clipping)) and the startup checks
([phase 8](#phase-8--verification-checkpointing-and-logging)) can tell expert parameters from dense ones. Megatron sets it only
when EP > 1. Here it is set always, which is equivalent because the
expert-data-parallel group *is* the data-parallel group at EP = 1.

### Checking it yourself

[`tools/check_experts.py`](tools/check_experts.py) builds both versions in one
process. The reference uses EP = 1 groups and the all-gather experts, with the
probability applied afterwards, as combine does. Then it rebuilds the groups
with EP = N and builds the all-to-all experts from the same seed. Each rank
feeds its local experts the rows routed to them and sums the partial results
over TP itself, which in a real run is the dispatcher's reduce-scatter. It
checks:

* **init:** the local experts are bit-identical to the matching slice of the
  reference, and the default and TP RNG streams end exactly where the
  reference left them;
* **forward and backward:** output, input gradient, probability gradient and
  every parameter gradient match the reference slice, for an uneven routing
  with empty experts and for one in which an entire EP rank receives no
  tokens;
* **tags**, the **expert RNG stream**, and that a wrong-length
  `tokens_per_expert` is rejected.

It runs the sequential experts in fp32 and the grouped experts in fp32 and bf16
(the `grouped_mm` kernels). For the fp32 runs it switches off TF32, which NGC
containers force on: the two paths round in different places, and TF32 turns
that into ~1e-3 errors.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_experts \
    --tensor-model-parallel-size 2 --expert-model-parallel-size 2
```

```
world=4 tp=2 ep=2 edp=1

rank 0 [ok] sequential float32  init: experts 0-3 equal the EP=1 slice
rank 0 [ok] sequential float32  init: default and TP RNG streams end where EP=1 left them
rank 0 [ok] sequential float32  tags: every expert param has allreduce=False
rank 0 [ok] sequential float32  uneven    rows 0-39: output and all grads match  (max rel err 3.6e-07 in output, tol 1e-05)
rank 0 [ok] sequential float32  idle-rank rows 0-96: output and all grads match  (max rel err 3.1e-07 in output, tol 1e-05)
...
rank 3 [ok] grouped    bfloat16 uneven    rows 39-96: output and all grads match  (max rel err 9.3e-03 in dfc2.weight, tol 3e-02)
rank 3 [ok] grouped    bfloat16 idle-rank rows 96-96: output and all grads match  (max rel err 0.0e+00 in output, tol 3e-02)
rank 3 [ok] grouped    bfloat16 rejects tokens_per_expert of the wrong length
rank 3 [ok] expert RNG: identical across EDP replicas
rank 3 [ok] expert RNG: different across EP and TP ranks

PASS
```

It passes for TP2 × EP2, EP4, EP2, TP2 and TP4 on 4 H100s. In fp32 the two paths
agree to ~3e-7, which is rounding. To confirm the tool can fail, three likely
bugs were patched in, and each was caught:

* forgetting to apply the probability: the probability gradient is missing;
* experts that keep their own TP all-reduce: output and input gradient are
  doubled;
* building only the local experts: the init and RNG-stream checks fail, and so
  do the gradients.

## Phase 4 — Router under sequence parallelism

Chapter 6 all-gathers the sequence *before* the router, so every TP rank routes
all `T` tokens identically. The all-to-all dispatcher doesn't gather: each TP
rank routes only its own `T / tp` shard, and different ranks route different
tokens. The router weight is still replicated, but three things computed from
it are now partial on each rank. In
[`model/moe/router.py`](model/moe/router.py) each is completed over TP, as
Megatron does. This is only active when the router is *sequence-partitioned*
(all-to-all dispatcher and TP > 1); the all-gather path is unchanged.

Megatron's all-gather dispatcher gathers *after* the router, so Megatron's
router always sees a shard under SP and always does this.

### The aux loss

The load-balancing loss for `E` experts and top-`k` is

```
aux = coeff · E / (k · T²) · Σ_i  P_i · f_i
        P_i = Σ_tokens score(token, i)     probability mass on expert i
        f_i = tokens routed to expert i
```

Both `P_i` and `f_i` are sums over tokens, and each rank only has its own. The
fix is asymmetric:

* `f_i` is a count, with no gradient. It is all-reduced over TP, and `T` becomes
  `T_local · tp`.
* `P_i` stays local. Each rank's loss is then `coeff · E / (k·T²) · Σ_i P_i^(rank) · f_i`,
  and the sum of those over the TP ranks is exactly the full-sequence loss. Each
  rank back-propagates only its own share, through its own tokens, and the TP
  sum of the router weight's gradient (below) puts the shares together.

What gets *logged* must be the full value, not rank 0's share. The same
all-reduce therefore also carries the detached probability sums, so every rank
can compute the full-sequence loss without a second collective:

```python
stats = torch.cat([tokens_per_expert.float(), scores.detach().sum(dim=0)])
dist.all_reduce(stats, group=mpu.get_tensor_model_parallel_group())
tokens_per_expert = stats[: self.num_experts]
sequence_probs = stats[self.num_experts :].unsqueeze(0)
num_tokens = num_tokens * self.tp_size
```

### The z-loss

`z = coeff · mean_tokens(logsumexp(logits)²)` is a mean. A rank's mean over its
`T / tp` tokens, times `1 / tp`, is its share of the mean over all `T`, so the
coefficient is divided by `tp` (Megatron's `moe_z_loss_coeff / tp_cp_group.size()`).

### The router weight's gradient

Each rank's router gradient now comes from its own tokens only, like a
LayerNorm's under SP. The weight is tagged with Megatron's marker,
`weight.sequence_parallel = True`.
`Transformer.parameters_for_sequence_parallel_allreduce()`, which every
`--grad-sync-impl` uses to decide what to sum over TP, now returns tagged
parameters as well as the LayerNorms. On the all-gather path it returns exactly
the same parameters as before, in the same order.

### Compiled routing

`--moe-compile-routing` fuses gating, top-k and both losses into one
`torch.compile` graph, and the count all-reduce can't go inside it. For a
sequence-partitioned router it is rejected at startup. [Phase 5](#phase-5--the-all-to-all-token-dispatcher) makes the
compiled permutations work with the new dispatcher, so compiled routing is
available with the all-to-all dispatcher at TP = 1.

### Checking it yourself

[`tools/check_router.py`](tools/check_router.py) runs two routers on the same
tokens and weights:
* the **reference** is the all-gather router on all `T` tokens;
* the **router under test** is the all-to-all router, with each TP rank on its
  shard.

The weight gradient of the router under test is summed over TP through
`parameters_for_sequence_parallel_allreduce()`, as the gradient sync does it.
Each rank then compares, for its own rows:
* the routing map, exactly;
* the probabilities;
* the logged aux loss;
* the input gradient;
* the router weight gradient.

The loss coefficients are large (aux 1.0, z 0.1), and every configuration also
runs with *no* main-loss gradient. A mis-scaled loss could otherwise hide behind
the main gradient: with the z-loss coefficient left undivided, the error is
only 2e-3 when the main gradient is present, but 0.71 without it.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_router \
    --tensor-model-parallel-size 2
```

```
world=4 tp=2 tokens=96 (48 per TP rank)

[ok] softmax pre_softmax=False main+aux+z routing map identical
[ok] softmax pre_softmax=False main+aux+z probs, aux loss and grads match  (max rel err 1.9e-07 in router weight grad)
[ok] softmax pre_softmax=False aux+z only routing map identical
[ok] softmax pre_softmax=False aux+z only probs, aux loss and grads match  (max rel err 2.3e-07 in router weight grad)
...
[ok] sigmoid pre_softmax=False aux+z only probs, aux loss and grads match  (max rel err 2.0e-07 in router weight grad)

PASS
```

It passes at TP = 2 and TP = 4, at rounding level (~2e-7). Three mutants each
fail six of the twelve checks:
* the counts not all-reduced: the logged aux loss is 75% off;
* the z-loss coefficient not divided by TP;
* the weight left untagged, so its gradient isn't summed: about 60% off.

## Phase 5 — The all-to-all token dispatcher

[Phases 2–4](#phase-2--communication-primitives) built the pieces; this phase puts them together.
`MoEAlltoAllTokenDispatcher` in
[`model/moe/token_dispatcher.py`](model/moe/token_dispatcher.py) is Megatron's
dispatcher of the same name, dropless. It runs exactly the eleven steps of
[the walkthrough in phase 2](#the-whole-flow-on-an-example), and
[`model/moe/moe_layer.py`](model/moe/moe_layer.py) uses it when
`--moe-token-dispatcher-type alltoall`.

### The layer

With the all-to-all dispatcher the MoE layer is simpler than chapter 6's. Each
TP rank routes its own sequence shard ([phase 4](#phase-4--router-under-sequence-parallelism)), and the tokens come back as
that same shard:

```python
tokens = hidden_states.reshape(-1, d)
probs, routing_map = self.router(tokens)
x, tokens_per_expert, permuted_probs = self.token_dispatcher.dispatch(tokens, probs, routing_map)
y = self.experts(x, tokens_per_expert, permuted_probs)
output = self.token_dispatcher.combine(y).reshape(shape)
```

Three things from chapter 6 are gone:
* the all-gather of the sequence before the router;
* the broadcast that kept routing identical across TP;
* the reduce-scatter at the end.

The all-gather path is unchanged. A 2-layer model at TP = 2 with SP gives
bit-identical loss and gradients to the [phase 4](#phase-4--router-under-sequence-parallelism) commit, with both expert
implementations.

### One host sync per layer

Every collective in steps 4, 5, 9 and 10 needs its split sizes as Python
integers. All of them are read off one table, the `[tp, ep, E]` count table
gathered in step 2, so there is exactly one device-to-host copy per layer:

```python
counts = self._gather_counts(routing_map.sum(dim=0))        # step 2, on the device
tokens, probs, sorted_indices, _ = permute_indexed(...)    # step 3, queued before the sync
splits = self._split_sizes(counts.tolist())                # the one sync
```

Permutation 1 is queued *before* the `.tolist()`, so the GPU has work while the
CPU waits. `tokens_per_expert`, which the experts need, is computed from the
table on the device and never crosses to the host.

With TP = EP = 1 there is nothing to exchange. The dispatcher stops after
permutation 1 and never syncs, so `--cuda-graph` still works there.

### The details

* **Communication dtype.** Under autocast, tokens are cast to bf16 *before* the
  all-to-all. The experts would cast them anyway, and this halves the bytes on
  the wire.
* **Permutation 2 is only needed with more than one local expert.** With one,
  the sort order is the identity, and the copy is skipped (Megatron's
  `num_local_experts > 1`).
* **The TP reduce-scatter runs in fp32,** then casts back, as in Megatron. It
  sums the two TP halves' partial fc2 outputs ([phase 3](#phase-3--experts-and-rng): no TP communication
  inside the experts).
* **No probabilities in step 11.** They were applied inside the expert, before
  fc2 ([phase 3](#phase-3--experts-and-rng)), so `unpermute_indexed` now accepts `probs=None` and just sums a
  token's top-k rows.
* **Compiled routing** (`--moe-compile-routing`) now covers this dispatcher too:
  permutation 1 and step 11 use the compiled `permute_indexed` /
  `unpermute_indexed`. The compiled *router* is still rejected for a
  sequence-partitioned router (TP > 1, see [phase 4](#phase-4--router-under-sequence-parallelism)), so in practice this means
  TP = 1 with any EP.

### What an expert's gradient now means

With EP, expert 3's tokens come from every DP rank in its EP group. Its
gradient after backward is therefore already the *sum* over those DP ranks,
where a dense parameter's gradient covers only its own rank's tokens. [Phase 6](#phase-6--gradient-sync)
has to take this into account: expert gradients are summed only over the
expert-data-parallel group, but divided by the full DP size.

## Phase 6 — Gradient sync

After backward, chapter 6 averages every gradient over DP. Under EP that is
wrong for the experts, in two ways, and
[`train/distributed.py`](train/distributed.py) now treats them separately, in
all six `--grad-sync-impl` variants.

### Which group, and what to divide by

The training loss is the mean of the DP ranks' micro-batch losses, so every
gradient must end up as `(1 / DP) · Σ over all DP micro-batches`.

* A **dense** gradient covers only this rank's micro-batch. It is summed over
  DP and divided by DP, as before.
* An **expert** gradient already covers every micro-batch in its EP group:
  the all-to-all brought those tokens here, and its backward brought their
  gradients back ([phase 5](#phase-5--the-all-to-all-token-dispatcher)). The other EP ranks hold *different* experts, so
  summing over DP would add unrelated experts together. It is summed over
  **EDP**, the ranks holding the same expert, and then divided by **DP**, not
  EDP. EP × EDP = DP, so the sum covers all DP micro-batches exactly once.

With TP = 1, EP = 2 on 4 GPUs (DP = 4, EDP = 2), rank 0 holds experts 0–3 and
already has the gradient from micro-batches 0 and 1; rank 2 has the same
experts' gradient from micro-batches 2 and 3:

| Parameter | Summed over | Divided by | Covers |
|---|---|---|---|
| attention, LayerNorm, router | DP {0, 1, 2, 3} | 4 | micro-batches 0–3 |
| E0–E3 | EDP {0, 2} | **4, not 2** | micro-batches 0–3 |

Dividing by EDP would make expert gradients EP times too large.

Which parameters are experts is read off the tag [phase 3](#phase-3--experts-and-rng) put on them,
Megatron's `param.allreduce = False`:

```python
def _grad_sync_group(param):
    if is_expert_param(param) and mpu.get_expert_model_parallel_world_size() > 1:
        return _expert_data_parallel_group()
    return _data_parallel_group()
```

At EP = 1 the EDP group *is* the DP group, so experts stay with the dense
gradients, exactly as in chapter 6 (Megatron likewise tags them only at
EP > 1). This matters more than it looks: putting them in their own messages
changes how NCCL chunks the reduction, and the gradients would move by ~2e-7.
As it is, every impl at EP = 1 gives bit-identical gradients to the [phase 5](#phase-5--the-all-to-all-token-dispatcher)
commit.

### In each impl

* `serial` picks the group per parameter.
* `coalesced` issues two coalesced blocks, dense over DP and expert over EDP,
  since a block is per group.
* The bucketed impls (`bucketed`, `bucketed-views`, `overlapped`, `fused`) add
  "expert" to the bucket key, next to dtype and the TP-sum flag, so a bucket is
  all-dense or all-expert, and each bucket knows its group. In the overlapped
  impls, dense and expert buckets fire from backward hooks on two different
  NCCL communicators. Every rank fires them in the same order, so they cannot
  deadlock against each other.

The bucket summary at startup now shows the split. At TP = 2, EP = 2:

```
[grad-sync] bucketed: 36 gradient tensors -> 3 buckets, 0.5 MiB (cap 25 MiB, largest 0.3 MiB); 1 of them hold the 12 replicated tensors needing a TP sum (6.5 KiB); 1 of them hold the 6 expert tensors reduced over EDP (0.3 MiB)
```

The TP sum of `sequence_parallel`-tagged gradients (LayerNorms and, since
[phase 4](#phase-4--router-under-sequence-parallelism), the router) is unchanged and still runs after the DP reduce. Expert
gradients never need it: the experts' TP communication is the dispatcher's
([phase 3](#phase-3--experts-and-rng)).

### Not yet

Two more things have to change before a real run at EP > 1. The gradient-norm
clipping is still per rank, and ranks holding different experts would clip by
different factors ([phase 7](#phase-7--global-gradient-norm-and-clipping)). The startup check still expects every parameter
to be identical across DP, which experts are not ([phase 8](#phase-8--verification-checkpointing-and-logging)).

### Checking it yourself

[`tools/check_grad_sync.py`](tools/check_grad_sync.py) runs one forward and
backward of a whole 2-layer MoE Transformer and syncs the gradients:
* the **reference** is chapter 6: EP = 1, the all-gather dispatcher, `serial`;
* **under test** is EP = N, the all-to-all dispatcher, and each
  `--grad-sync-impl` in turn.

Both are built from the same seed and each DP rank trains on the same
micro-batch in both. After the sync, every gradient must equal the
reference's: a dense parameter by name, an expert by its slice of the
reference's experts. This one comparison covers the dispatcher's backward
([phase 5](#phase-5--the-all-to-all-token-dispatcher)), the router's TP sum ([phase 4](#phase-4--router-under-sequence-parallelism)) and the EDP sum and DP division
(this phase). Both expert implementations run, in fp32 with TF32 off.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_grad_sync \
    --tensor-model-parallel-size 1 --expert-model-parallel-size 2
```

```
world=4 tp=1 ep=2 dp=4 edp=2

rank 0 [ok] sequential serial         54 grads (24 expert) match EP = 1  (max rel err 7.1e-07 in blocks.0.mlp.router.weight)
rank 0 [ok] sequential coalesced      54 grads (24 expert) match EP = 1  (max rel err 7.1e-07 in blocks.0.mlp.router.weight)
...
rank 0 [ok] grouped    overlapped     36 grads (6 expert) match EP = 1  (max rel err 7.1e-07 in blocks.0.mlp.router.weight)
rank 0 [ok] grouped    fused          36 grads (6 expert) match EP = 1  (max rel err 7.1e-07 in blocks.0.mlp.router.weight)
...

PASS
```

It passes on 4 GPUs at TP×EP = 1×2, 2×2, 1×4, 2×1, 4×1 and 1×1, with the
largest error 1.3e-6. Two mutants:
* expert gradients reduced over DP instead of EDP (the [phase 5](#phase-5--the-all-to-all-token-dispatcher) behaviour):
  all 48 checks fail, by 140% to 970%;
* expert gradients divided by EDP instead of DP, in `serial` only: exactly the
  `serial` checks fail, by 100%, i.e. the gradients are EP = 2 times too large.

## Phase 7 — Global gradient norm and clipping

Chapter 6 clips each rank's gradients by **that rank's own** norm
(`torch.nn.utils.clip_grad_norm_` on its local parameters). That is only right
when one rank holds the whole model:
* **Under TP** the ranks hold different shards, so their norms differ. The
  replicated parameters (embedding, LayerNorms, router, row-parallel biases)
  have identical gradients on every TP rank, but get scaled by different
  factors and drift apart whenever clipping kicks in.
* **Under EP** it is worse. DP ranks in an EP group hold different experts, so
  their norms differ, and even the attention weights they share would be
  scaled differently: the DP replicas diverge.

`clip_grad_norm` in [`train/distributed.py`](train/distributed.py) now uses
Megatron's norm: the norm of the whole model's gradient, the same on every
rank. When TP = PP = EP = 1 a rank's own norm already is that, and the code is
chapter 6's, bit for bit.

### Counting every gradient exactly once

After the sync ([phase 6](#phase-6--gradient-sync)), the copies of each gradient are:

| Gradient | Identical across | One copy in each |
|---|---|---|
| dense TP shard (attention, LM head) | DP | TP × PP group |
| dense, replicated across TP (embedding, LayerNorms, router, row biases) | DP and TP | TP × PP group, on TP rank 0 |
| expert TP shard | EDP | TP × EP × PP group |

So, as in Megatron:

```python
dense_sq  = Σ ‖g‖²  over dense params, TP replicas on TP rank 0 only;  all-reduce over TP × PP
expert_sq = Σ ‖g‖²  over expert params (EP > 1);                       all-reduce over TP × EP × PP
norm = sqrt(dense_sq + expert_sq)
```

"On TP rank 0 only" is Megatron's `param_is_not_tensor_parallel_duplicate`: a
parameter counts on every TP rank if it is tagged `tensor_model_parallel`
(a shard), otherwise only on TP rank 0. `ColumnParallelLinear`'s weight and
bias and `RowParallelLinear`'s weight now carry that tag; the grouped experts'
stacked shards already did. At EP = 1 the experts are counted with the dense
part, like they are synced with it.

Every rank then multiplies all its gradients by the same
`min(1, max_norm / (norm + 1e-6))`. Duplicates are scaled too; they just
aren't counted twice.

`--clip-from-buckets` takes the norm over the flat buffers. A buffer that
holds only counted tensors contributes its whole flat buffer. One that mixes
shards with TP replicas (a dense bucket without SP holds both) contributes its
counted views instead. The rescale is still one multiply per buffer.

### A bug this found: the row-parallel bias under SP

The first run of the check below was 0.28% off at TP = 2. The cause was not the
norm. `RowParallelLinear` adds its bias *after* the reduce-scatter, to this
rank's sequence shard only. Its gradient is therefore partial, like a
LayerNorm's, but nothing summed it over TP. Since chapter 6, the attention
output projection's bias has been drifting apart across TP ranks under SP.

The fix is Megatron's (`layers.py`, `RowParallelLinear`): under SP the bias is
tagged `sequence_parallel = True`. Then
`parameters_for_sequence_parallel_allreduce()` returns it, and every
`--grad-sync-impl` sums it over TP; the TP-sum bucket grows from 12 to 14
tensors on the test model. This changes TP + SP runs from chapter 6, as the
global norm does when clipping is active.

### Checking it yourself

[`tools/check_grad_norm.py`](tools/check_grad_norm.py) runs one forward and
backward of a 2-layer MoE Transformer, syncs, and checks `clip_grad_norm`
against a reference computed without the code under test:
* every rank sums its gradients' squares in fp64, each divided by the number
  of ranks holding an identical copy;
* these sums are all-reduced over the whole world.

Copies across DP and EDP follow from the sync. Copies across TP are found by
*looking*: a gradient that is equal on every TP rank is a replica, anything
else a shard. Nothing in the reference reads the tags. That is what caught the
row-bias bug: the code's tags said "replica", the gradients said otherwise.

For the stock path, `fused` and `fused --clip-from-buckets`, it checks:
* the norm matches the reference;
* the norm is bit-identical on every rank;
* under the threshold, the gradients are untouched;
* over it, every gradient is scaled by exactly the coefficient;
* at EP > 1, the norm equals the same model's at EP = 1.

At EP = 1 it uses chapter 6's configuration, expert fc2 bias included. The
norm chapter 6 would have used is printed alongside.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_grad_norm \
    --tensor-model-parallel-size 2 --expert-model-parallel-size 2
```

```
world=4 tp=2 ep=2 dp=2 edp=1

rank 0 [ok] sequential serial                     norm 2.611706 matches reference 2.611706  (rel err 6.5e-08; 15 TP replicas counted once)
rank 0 [ok] sequential serial                     norm bit-identical on all 4 ranks
rank 0 [ok] sequential serial                     under the threshold: gradients untouched
rank 0 [ok] sequential serial                     over it: every gradient scaled by 0.5000  (max rel err 0.0e+00)
rank 0 [ok] sequential serial                     norm equals EP = 1 (2.611706)  (rel err 0.0e+00)
rank 0        sequential serial                     chapter 6's per-rank norm: 2.344739 .. 2.359141
...

PASS
```

It passes on 4 GPUs at TP×EP = 2×2, 1×2, 1×4, 2×1, 4×1 and 1×1, within
1.1e-7. The last line shows what is being fixed: chapter 6's norms differ
across ranks and are all too low, by about 10% at TP = 2, EP = 2. At TP = 1,
EP = 2 they range from 1.933 to 1.980 against a true 2.016.

Four mutants are each caught:
* TP replicas counted on every TP rank: the norm is 29% too large;
* the expert part summed over TP × PP instead of TP × EP × PP: 2–4% low, and
  the ranks disagree;
* chapter 6's per-rank norm: 2–10% low, and the ranks disagree;
* the row-parallel bias left untagged (the bug above): 0.28% off.

Not covered here: PP. Its stages only change which ranks the two all-reduces
span, and [phase 9](#phase-9--end-to-end-runs) runs pipeline + EP end to end.

## Phase 8 — Verification, checkpointing and logging

Two pieces of chapter 6 still assumed "all DP replicas are identical":
* the startup check that every DP rank built the same model;
* checkpointing, where only DP rank 0 writes.

Under EP both are wrong. The DP ranks of an EP group hold different experts,
so the check would fail on the first run, and DP rank 0's file would hold
only its own experts.

### Where each parameter lives, and the consistency check

`verify_parameter_consistency` in [`train/distributed.py`](train/distributed.py)
replaces `verify_initial_parameter_consistency`. Each check broadcasts the
group's first rank's copy and compares bit for bit:

| Parameters | Must be identical across |
|---|---|
| dense (attention, embedding, LayerNorms, router, LM head) | DP |
| experts, when EP > 1 | EDP |
| anything not tagged `tensor_model_parallel` (the replicas) | TP |

At EP = 1 the experts are checked with the dense part, across DP, as they are
synced with it. The replica check across TP uses the tags from [phase 7](#phase-7--global-gradient-norm-and-clipping).

#### Every parameter, module by module

The three lists are built from two tags:

```python
expert   = [(n, p) for n, p in params if _reduced_over_expert_data_parallel(p)]
dense    = [(n, p) for n, p in params if not _reduced_over_expert_data_parallel(p)]
replicas = [(n, p) for n, p in params if not getattr(p, "tensor_model_parallel", False)]
```

`dense` and `expert` *partition* the parameters, by which data-parallel group
holds identical copies. `replicas` cuts across both: every parameter that is
not a TP shard. So each parameter is in exactly one of `dense` / `expert`, and
may also be in `replicas`.
* **`expert`**: tagged `allreduce=False` (`_mark_expert_params`) **and**
  EP > 1. At EP = 1 the experts fall into `dense`.
* **`dense`**: everything else.
* **`replicas`**: anything without `tensor_model_parallel = True`. That tag is
  set on `ColumnParallelLinear`'s weight and bias, `RowParallelLinear`'s
  weight, and the grouped experts' `fc1_weight`, `fc1_bias`, `fc2_weight`.

The tables below go top to bottom through an MoE model in the main EP
configuration: TP > 1 with SP, EP > 1, the all-to-all dispatcher. The
*Backward* column says how each parameter's local gradient is formed, and
whether it also needs a sum over TP. That TP sum ([phase 4](#phase-4--router-under-sequence-parallelism) / chapter 6) is for
`parameters_for_sequence_parallel_allreduce()`: every
`SequenceParallelLayerNorm`, and anything tagged `sequence_parallel`.

Two steps apply to every row after backward and are not repeated:
* **DP sync ([phase 6](#phase-6--gradient-sync)):** dense gradients are summed over DP, ÷ DP. Expert
  gradients are summed over EDP, ÷ DP; the all-to-all already brought in the
  tokens of every EP rank, so the sum covers every micro-batch exactly once.
* **Gradient norm ([phase 7](#phase-7--global-gradient-norm-and-clipping)):** TP shards count on every TP rank, replicas on TP
  rank 0 only. The dense squared norm is summed over TP × PP, the expert one
  over TP × EP × PP.

**Embedding (first pipeline stage)**

| Parameter | dense / expert | replica? | Backward |
|---|---|---|---|
| `token_embedding.weight` | dense | yes | The embedding runs on the full sequence on every TP rank and is then split by `scatter_to_sequence_parallel_region`. That split's backward is an all-gather, so every TP rank gets the full output gradient and computes an identical, complete embedding gradient. No TP sum. It is not tied to the LM head, so there is no cross-stage embedding all-reduce. |

Rotary embeddings have no parameters.

**Each transformer block: attention half**

| Parameter | dense / expert | replica? | Backward |
|---|---|---|---|
| `norm1.weight`, `.bias` | dense | yes | Runs on this rank's sequence shard, so the gradient is partial. Summed over TP (a `SequenceParallelLayerNorm`). |
| `attn.q_proj/k_proj/v_proj.weight`, `.bias` | dense | no, TP shard | Attention all-gathers the sequence first; that all-gather's backward is a reduce-scatter of the input gradient. Each rank's weight shard sees all tokens, so its gradient is complete. No TP sum. |
| `attn.out_proj.weight` | dense | no, TP shard | Its forward reduce-scatter has an all-gather backward, so the full output gradient reaches every rank. The shard gradient is complete. No TP sum. |
| `attn.out_proj.bias` | dense | yes | Added after the reduce-scatter, to this rank's sequence shard only, so partial. Tagged `sequence_parallel` and summed over TP (the phase 7 fix). |
| `norm2.weight`, `.bias` | dense | yes | As `norm1`: partial, summed over TP. |

**Each block: MoE half (`mlp` is an `MoELayer`)**

| Parameter | dense / expert | replica? | Backward |
|---|---|---|---|
| `mlp.router.weight` | dense | yes | With all-to-all and TP > 1 the router scores only this rank's sequence shard. Its logits gradient, and the aux / z-loss gradients, cover that shard only, so the weight gradient is partial. Tagged `sequence_parallel` and summed over TP (phase 4). |
| sequential `local_experts.{i}.fc1.weight`, `.bias` | expert | no, TP shard | The dispatcher gathers tokens over TP × EP (all-to-all, then TP all-gather). Every TP rank's expert sees every token routed to it from the whole TP × EP group, so the shard gradient is complete. No TP sum. The expert skips its own TP collective (`explicit_expert_comm`). In backward, the dispatcher's TP all-gather becomes a reduce-scatter that sums the partial input gradients. |
| sequential `local_experts.{i}.fc2.weight` | expert | no, TP shard | Its output is a partial sum handed to the combine. The combine's reduce-scatter and all-to-all become an all-gather and a reverse all-to-all in backward, so the full output gradient, already multiplied by the router probability, reaches the expert. The shard gradient is complete. |
| sequential `local_experts.{i}.fc2.bias` | expert | yes | Absent on this path: a bias cannot be added to a partial sum without counting it TP times. |
| grouped `fc1_weight`, `fc1_bias`, `fc2_weight` | expert | no, TP shard | As the sequential experts, stacked. `fc1_bias`'s gradient is a per-expert segment sum (`_SegmentBroadcast`). |
| grouped `fc2_bias` | expert | yes | `None` on this path. |

The token dispatcher has no parameters.

**A non-MoE block** (when `moe_layer_freq > 1`, `mlp` is the plain `MLP`)

| Parameter | dense / expert | replica? | Backward |
|---|---|---|---|
| `mlp.fc1.weight`, `.bias` | dense | no, TP shard | As `q_proj`: the sequence is all-gathered first, so the gradient is complete. |
| `mlp.fc2.weight` | dense | no, TP shard | As `out_proj.weight`. |
| `mlp.fc2.bias` | dense | yes | As `out_proj.bias`: partial, tagged `sequence_parallel`, summed over TP. |

**Output (last pipeline stage)**

| Parameter | dense / expert | replica? | Backward |
|---|---|---|---|
| `final_norm.weight`, `.bias` | dense | yes | Runs on the sequence shard, so partial. Summed over TP. |
| `lm_head.weight` (column-parallel over vocab, no bias) | dense | no, TP shard | The output is gathered over TP (`gather_output=True`); in backward that becomes a split, so each rank gets the gradient for its vocab slice. Its input was all-gathered from the sequence shards, so the input's backward is a reduce-scatter. The shard gradient is complete. |

In other configurations:
* **TP > 1 without SP:** nothing is partial across TP. Norms, biases and the
  router see the full sequence, their gradients are already identical on
  every TP rank, and nothing gets the TP sum. The column-parallel layers'
  `copy_to_tensor_model_parallel_region` all-reduces the input gradient
  instead.
* **All-gather dispatcher (chapter 6, EP = 1):** the MoE layer gathers the
  full sequence before the router, so the router's gradient is identical
  across TP and it is not tagged. The experts do their own TP collectives
  (all-reduce after `fc2`, input-gradient all-reduce for `fc1`). `fc2.bias`
  exists, is added after that all-reduce, and its gradient is identical
  across TP.
* **EP = 1:** expert parameters are synced and normed with the dense ones,
  over DP.
* **TP = 1:** the TP sum and the TP-rank-0 rule are no-ops. Only the DP / EDP
  sync and the global norm remain.

Some parameters are checked twice. A LayerNorm weight, for example, is in
`dense` and `replicas`, so it is compared across both DP and TP. On the
all-to-all path every expert parameter is a TP shard, so the experts are
compared only across EDP.

#### At startup and at the end

The trainer now runs the check twice. At startup it catches a seeding bug, as
before. After the last step (`when="final"`) it catches the other way to break
the invariant: replicas that started identical and drifted apart because a
gradient was synced over the wrong group, or the ranks clipped by different
factors. That is Megatron's `check_param_hashes_across_dp_replicas`. Both
checks are cheap next to a training run: one broadcast per parameter.

Every rank checks everything, and the verdict is agreed with one all-reduce
over the world. A mismatch raises on every rank at once, instead of the rank
that found it raising while the others wait in their next broadcast. The
error names the parameter and the axis, e.g.
`'blocks.0.mlp.experts.fc1_weight' across EDP (src 1, max|delta|=1.000e-03)`.
On success rank 0 prints what it compared, e.g.
`[verify] initial params identical: N dense across DP (2), M expert across EDP (2)`.

### Checkpoints: one file per distinct shard

A rank's `state_dict()` is its `(pp, tp, ep)` block of the model. Two ranks
hold the same block exactly when they are in the same EDP group, so the first
rank of each EDP group writes (`_writes_checkpoint` in
[`train/trainer.py`](train/trainer.py)). At EP = 1, EDP = DP and that is
chapter 6's rule. At EP = 2 on 4 GPUs (TP = 1), ranks 0 and 1 write instead of
rank 0 alone.

Files are named as Megatron names its own: `_ep{e}` is added only when EP > 1,
so EP = 1 runs keep chapter 6's names.

| Layout (4 GPUs) | Writers | Files |
|---|---|---|
| TP = 2, EP = 1 | ranks 0, 1 | `final_pp0_tp0.pt`, `final_pp0_tp1.pt` |
| TP = 1, EP = 2 | ranks 0, 1 | `final_pp0_tp0_ep0.pt`, `final_pp0_tp0_ep1.pt` |
| TP = 2, EP = 2 | ranks 0–3 | `final_pp0_tp{0,1}_ep{0,1}.pt` |

Each file also records `ep_rank`, `ep_size` and `local_experts`, the
`(start, stop)` range of global expert ids it holds. Its keys use *local*
indices: `local_experts.0` on EP rank 1 is global expert 4 when there are 8
experts and EP = 2. The grouped experts' stacked weights are this rank's rows.
Like Megatron's non-distributed checkpoints, each EP rank's file also carries
a copy of the dense parameters.

### Logging

The throughput line and the save messages count EP:

```
... tok/s (global, 4 DP × 1 TP = 4 ranks, EP 2)
  saved 2 model shard(s) at step 500
```

The shard count is TP × PP × EP, the number of files written per save.

### Checking it yourself

[`tools/check_checkpoint.py`](tools/check_checkpoint.py) trains the same model
twice for two steps of SGD with the fused gradient sync and clipping (max
norm 0.5, which clips). One run is at EP = 1 and one at EP = N, with the same
seed and data. Both save with the trainer's own helpers, for sequential and
grouped experts. It checks:
* the final consistency check passes;
* the experts really do differ across the EP group, so the pass is not
  vacuous;
* when one rank's copy of a dense parameter (DP), an expert parameter (EDP) or
  a replicated parameter (TP) is nudged by 1e-3, every rank raises, and the
  error names that parameter and axis;
* exactly the ranks with EDP rank 0 wrote, with the expected file names and
  EP metadata;
* the EP shards, reassembled by global expert id, equal the EP = 1
  checkpoint, and the dense parameters are identical in every EP shard.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_checkpoint \
    --tensor-model-parallel-size 1 --expert-model-parallel-size 2
```

```
world=4 tp=1 ep=2 dp=4 edp=2
...
rank 0 [ok] grouped    EP=2 final consistency check passes
rank 0 [ok] grouped    EP=2 experts differ across the EP group
rank 0 [ok] grouped    EP=2 nudged blocks.0.attn.q_proj.weight caught across DP on every rank
rank 0 [ok] grouped    EP=2 nudged blocks.0.mlp.experts.fc1_weight caught across EDP on every rank
rank 0 [ok] grouped    EP=2 writers are ranks [0, 1]  (expected [0, 1])
rank 0 [ok] grouped    EP=1 files ['final_pp0_tp0.pt']
rank 0 [ok] grouped    EP=2 files ['final_pp0_tp0_ep0.pt', 'final_pp0_tp0_ep1.pt']
rank 0 [ok] grouped    tp0: EP metadata and expert ranges  [(0, 4), (4, 8)]
rank 0 [ok] grouped    tp0: 2 EP shards reassemble to the EP = 1 checkpoint  (36 tensors, max rel err 4.1e-07)
...

PASS
```

It passes on 4 GPUs at TP×EP = 1×2, 2×2 and 1×4. The reassembled shards match
EP = 1 within 4.8e-7: two SGD steps on gradients that agree to about 1e-6
([phase 6](#phase-6--gradient-sync)).

Seven mutants are each caught:
* experts checked across DP: the final check fails on a correct run;
* the EDP check skipped: the nudged expert goes unnoticed;
* the verdict kept local: the ranks that found nothing don't raise;
* only DP rank 0 writes (chapter 6's rule): EP rank 1's experts are missing;
* no `_ep` suffix: both EP ranks write the same file;
* the expert norm summed over TP × PP ([phase 7](#phase-7--global-gradient-norm-and-clipping)'s bug): the final check
  fails, because the EP ranks clipped by different factors, and the
  embedding differs between EP shards;
* expert gradients synced over DP ([phase 6](#phase-6--gradient-sync)'s bug): the final check fails,
  and the reassembly is 19% off EP = 1.

Not covered here: PP. Its stages only add a `_pp{p}` index and a smaller
parameter list per check. [Phase 9](#phase-9--end-to-end-runs) runs pipeline + EP end to end.

## Phase 9 — End-to-end runs

This phase runs the real trainer, `train.train`, on wikitext-2 in every
layout and compares the loss curves. No code changed.

### How it was verified

* **Same data everywhere.** The global batch (batch per DP rank ×
  micro-batches × DP) and the seed are kept fixed. `DistributedSampler` deals
  one shuffled list to the DP ranks in turn, so every layout sees the same
  sequences at every step.
* **The right reference.** The baseline is the all-gather dispatcher at
  EP = 1 with `--no-moe-expert-fc2-bias`, the same math as the all-to-all
  path. TP and PP start from different initial weights than TP = PP = 1, so
  each of those layouts is compared with itself at EP = 1.
* **A noise floor first.** In fp32 with dropout 0, a rerun is bit-identical.
  A run that changes only the summation order (`--grad-sync-impl fused`)
  drifts slowly as training amplifies rounding differences. A correct EP run
  should drift like that, and no more.
* **Compared:** all-to-all at EP = 1, 2 and 4, with sequential and grouped
  experts, TP + SP + EP, and PP + EP. Every curve stays at the noise floor,
  the aux loss included. The [phase 8](#phase-8--verification-checkpointing-and-logging) consistency check passes at the end of
  every run.
* **Mutants.** [Phase 6](#phase-6--gradient-sync)'s two gradient-sync bugs were rerun end to end:
  expert gradients summed over DP, and divided by EDP instead of DP. Both
  show up clearly above the noise floor.
* **Throughput and memory** were measured in bf16 with grouped GEMM.

### Findings

* **A loss curve is a weak detector.** Both mutants pass the consistency
  check, since every copy stays identical, just wrong. Both also train to
  nearly the same final loss. They only stand out against a tight reference
  in the first steps. Dividing by EDP doubles the expert gradients, which
  Adam mostly normalizes away. That is why [phases 5–7](#phase-5--the-all-to-all-token-dispatcher) test gradients directly.
* **The pipeline loop straddles epochs.** When a DP rank's shard holds an odd
  number of micro-batches, a step takes the last micro-batch of one epoch and
  the first of the next. The single-stage loop starts each epoch on a step
  boundary instead, so after the first epoch PP and PP = 1 train on
  different batches. This isn't EP, and dates from chapter 5; it is why PP
  is only compared with PP.
* **EP is slower on this model, and saves little memory.** The experts are a
  minority of the parameters here; the embedding and LM head dominate. Each
  MoE layer adds a count exchange, a host sync and two all-to-alls, and on one
  node that costs more than the expert GEMMs it splits. The all-to-all
  dispatcher at EP = 1, with no communication, is as fast as all-gather. EP
  pays off when the experts are what doesn't fit. [Phase 10](#phase-10--drop-and-pad-and-cuda-graphs) removes the host
  sync.

## Phase 10 — Drop-and-pad and CUDA graphs

The dropless all-to-all dispatcher can't be captured in a CUDA graph. Its
split sizes depend on the routing, and every MoE layer copies them to the host
([phase 5](#phase-5--the-all-to-all-token-dispatcher)). `--cuda-graph` therefore refused TP or EP > 1 with it. Megatron's
answer is **drop-and-pad**, which is what this phase adds. It is the same three
flags, under the same names:

| Flag | Meaning | Default |
|---|---|---|
| `--moe-expert-capacity-factor F` | each expert takes at most `capacity` of a rank's tokens; the rest are dropped | off (dropless) |
| `--moe-pad-expert-input-to-capacity` | and exactly `capacity`: underfull experts are padded with probability-0 rows | off |
| `--moe-token-drop-policy` | which tokens an over-capacity expert keeps: the most probable (`probs`) or the earliest (`position`) | `probs` |

Both need the all-to-all dispatcher. The all-gather dispatcher sizes its
permutation as `T · k`, and EP = 1 can use the all-to-all one too.

### Capacity, dropping and padding

An expert's **capacity** is the most tokens it takes from **one rank's**
tokens, not from the whole batch:

```
capacity = ceil(T · k / E · F), capped at T
```

* `T` is this rank's token count. Under SP, it is the rank's sequence shard.
* `k` is the top-k, the number of experts each token is routed to.
* `E` is the number of experts.
* `F` is `--moe-expert-capacity-factor`.

The router hands out `T · k` slots in total. Divided by `E`, that is each
expert's **fair share**, if routing were perfectly balanced. `F` scales that
share: 1.0 is exactly the fair share, 1.5 gives 50% headroom, 0.5 gives half.
The cap at `T` is there because a token can go to an expert only once.

**Example.** A rank holds `T = 128` tokens, with `k = 2` and `E = 8`. The
router hands out 256 slots, so the fair share is 32 per expert:

| `F` | capacity |
|---|---|
| 0.5 | 16 |
| 1.0 | 32 |
| 1.5 | 48 |
| 4.0 (= `E / k`) | 128: every token, so nothing is ever dropped |

At `F = 1.0` (capacity 32), suppose this rank's router splits unevenly:

| Expert | Tokens routed | Kept | Dropped | Padding rows (with padding) |
|---|---|---|---|---|
| E0 | 40 | 32 | 8 | 0 |
| E1 | 25 | 25 | 0 | 7 |
| E2 | 32 | 32 | 0 | 0 |
| … | … | … | … | … |

* **Over capacity (E0).** The expert keeps 32 tokens and drops 8. With
  `--moe-token-drop-policy probs` it keeps the 32 the router gave it with the
  highest probability; with `position`, the earliest 32.
* **Under capacity (E1).** Without padding, the expert simply processes 25
  rows. With `--moe-pad-expert-input-to-capacity` it is topped up to exactly
  32 with 7 tokens that didn't choose it. Their probability is 0, so they add
  nothing to the output or the gradients.
* **A dropped token** loses only that expert's contribution. With top-2 it
  usually still has its other expert. A token dropped by both of its experts
  leaves the MoE layer as 0, so only the residual carries it.

Capacity is applied **per rank**, so no rank needs to know what the others
routed. With padding, every rank sends exactly `capacity` rows to each
expert. Each expert therefore receives exactly `TP × EP × capacity` rows:
at TP = 1, EP = 2 and capacity 32, that is 64 rows every step. Every shape and
split size becomes a constant, and that is what makes the layer capturable.

The router applies all this after the top-k (`apply_router_token_dropping`
in [`model/moe/moe_utils.py`](model/moe/moe_utils.py), as in Megatron's
router). Each expert's column of the routing map keeps its `capacity` best
tokens. With padding, the map becomes exactly that capacity mask.

The aux loss is computed from the logits, before dropping, as in Megatron.

Two details differ from Megatron:
* **Capacity is capped at T.** A token can go to an expert only once.
  Megatron caps it in the router but not in the dispatcher, so with a large
  factor the two disagree about the row count.
* **Ties are broken by a stable sort** where Megatron uses `topk`. The
  padding candidates all tie at 0, so the padding becomes the earliest
  unselected tokens: reproducible, and the same on every run.

What the factor costs on the test layer below (8 experts, top-2, a sharpened
router), per rank:

| Tokens per rank | Factor | Capacity | Routed slots dropped | Padding rows |
|---|---|---|---|---|
| 64 (TP 2) | 0.5 | 8 | 64 of 128 | 0 |
| 128 (TP 1) | 1.0 | 32 | 10–20 of 256 | as many as dropped |
| 128 (TP 1) | 1.5 | 48 | 0 | 128 |

At factor 1.0 the experts hold exactly `T · k` rows between them, so every
dropped slot is matched by one padding row somewhere else.

### The dispatcher with every size constant

With padding, every rank sends exactly `capacity` rows to each expert, so the
dispatcher ([`model/moe/token_dispatcher.py`](model/moe/token_dispatcher.py),
`_dispatch_padded`) can work out every size from the shapes alone. Here is
the difference on one small layout.

**The setup.** TP = 1, EP = 2 and 4 experts: rank 0 holds E0 and E1, and
rank 1 holds E2 and E3. Each rank has `T = 8` tokens and top-2, so 16 routed
slots. With `F = 1`, capacity = 16 / 4 = 4. This step the router splits the
tokens unevenly:

| Routed to | E0 | E1 | E2 | E3 | total |
|---|---|---|---|---|---|
| from rank 0 | 6 | 2 | 5 | 3 | 16 |
| from rank 1 | 5 | 5 | 3 | 3 | 16 |

Follow rank 0 through dispatch.

**Dropless: every size comes from the routing.**
1. **Count all-gather.** Rank 0 knows what it routed, but not that rank 1
   sends it 5 + 5 = 10 rows. The ranks all-gather their per-expert counts,
   the table above, over TP × EP.
2. **Host sync.** NCCL takes split sizes as Python ints, so the table is
   copied from the GPU to the host (`.tolist()`). The CPU waits for the GPU.
3. **Permutation 1.** Rank 0's 16 slots are sorted by expert: E0 6 rows, E1 2,
   E2 5, E3 3. The total, `T · k = 16`, is known in advance, but the per-expert
   sizes aren't.
4. **All-to-all over EP.** Rank 0 sends 6 + 2 = 8 rows to itself and 5 + 3 = 8
   to rank 1, and receives 8 from itself and 10 from rank 1, 18 rows in all.
   The split lists `[8, 8]` and `[8, 10]` change every step.
5. **Permutation 2.** The 18 rows arrive grouped by source rank:
   `[r0→E0: 6 | r0→E1: 2 | r1→E0: 5 | r1→E1: 5]`. The experts want them grouped
   by expert: `[E0: 6 + 5 | E1: 2 + 5]`. `_sort_chunks` splits at
   `[6, 2, 5, 5]` and reorders, and those sizes come from the host table too.
6. **`tokens_per_expert`** = `[11, 7]`, read from the table.

**Drop-and-pad: every size is a constant.** The router has already made each
expert's count exactly 4 per rank. On rank 0, E0 keeps 4 of its 6 and drops 2;
E1 keeps its 2 and gets 2 padding rows; E2 drops 1; E3 gets 1 padding row.
1. **No count all-gather.** Every rank already knows every other rank sends
   exactly 4 rows per expert.
2. **No host sync.** Every size is `capacity` times a group size, all Python
   ints computed from shapes.
3. **Permutation 1** (`permute_padded`) gives 4 experts × 4 = 16 rows:
   `[E0: 4 | E1: 4 | E2: 4 | E3: 4]`.
4. **All-to-all over EP.** Rank 0 sends 8 and receives 8 from each rank, every
   step. Equal splits, so no split lists are needed at all.
5. **Permutation 2.** The rows arrive as `[r0→E0: 4 | r0→E1: 4 | r1→E0: 4 | r1→E1: 4]`.
   Viewed as `[2 sources, 2 local experts, 4, H]` and transposed to
   `[2 local experts, 2 sources, 4, H]`, they become `[E0: 4 + 4 | E1: 4 + 4]`.
   It's a fixed reshape, the same every step.
6. **`tokens_per_expert`** = `[8, 8]`, which is `tp · ep · capacity` = 1 · 2 · 4,
   known before anything runs.

With TP > 1 there is one more exchange between steps 4 and 5: an all-gather
over TP, so both halves of each expert see every row. Dropless, it needs each
TP rank's row count, again from the host table. Drop-and-pad, every TP rank
holds the same count, so it is an equal all-gather. Every count above is
multiplied by `tp`.

In short:

| Step | Dropless | Drop-and-pad |
|---|---|---|
| exchange the per-expert counts over TP × EP | every layer | not needed |
| copy the sizes to the host | every layer | not needed |
| permutation 1 | flat sort, `T · k` rows, per-expert sizes vary | per-expert sort, `E · capacity` rows (`permute_padded`) |
| all-to-all over EP, all-gather over TP | split sizes change every step | equal splits, always |
| permutation 2 | split by data-dependent sizes, reorder (`_sort_chunks`) | fixed reshape `[tp·ep, E_local, cap] → [E_local, tp·ep, cap]` |
| rows per local expert (`tokens_per_expert`) | read from the counts | `tp · ep · capacity`, a constant |

The padding rows are real rows. They go through the all-to-all and the
experts, and are multiplied by their probability, 0, before `fc2`. With no
`fc2` bias on this path ([phase 3](#phase-3--experts-and-rng)) their output, and the gradient they send
back, is exactly 0. They also keep the grouped GEMM's input *compact*: the
`offs[-1]` caveat from [Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels) (rows past the last offset are left unwritten)
does not arise, because every row is counted.

Dropping *without* padding is also supported, as in Megatron, but it is not
static. The row count after permutation 1 is no longer `T · k`, so the counts
are read on the host *before* that permutation, even at TP = EP = 1.

### `--cuda-graph`

`_check_cuda_graph_args` in [`train/train.py`](train/train.py) now asks for:
* grouped GEMM, because the sequential loop copies `tokens_per_expert` to the
  host;
* and, for the MoE dispatcher, either:
  * the all-gather dispatcher with compiled routing (chapter 6), or
  * the all-to-all dispatcher with drop-and-pad.

Compiled routing is no longer required on the all-to-all path. Its eager
router and permutations never sync, and it can't be compiled at TP > 1
anyway ([phase 4](#phase-4--router-under-sequence-parallelism)). Dropless all-to-all at TP or EP > 1, and dropping without
padding, are refused with a message naming the flags to add.

### Checking it yourself

[`tools/check_drop_and_pad.py`](tools/check_drop_and_pad.py) checks on
every rank:
* **The router's masks** match a Python loop over experts. That covers 2 token
  counts, 4 factors, both policies, with and without padding.
* **Padding changes nothing.** Drop-and-pad equals drop-only: the output, the
  aux loss, the input gradient and every router and expert gradient.
* **EP changes nothing.** Drop-and-pad at EP = N equals drop-and-pad at
  EP = 1, with the expert gradients summed over the EP group as in [phase 5](#phase-5--the-all-to-all-token-dispatcher).
  Each rank drops from its own tokens, so the same tokens are dropped.
* **No drops is dropless.** With `F = E / k` the capacity is all `T`
  tokens, and drop-and-pad equals the dropless layer.
* **At TP = EP = 1**, drop-only equals a per-token reference built from the
  router's output and the experts' weights.
* **No host sync.** bf16 forward and backward run under
  `torch.cuda.set_sync_debug_mode("error")`. The dropless layer is run too,
  and must trip it, so the check is known to work.
* **The graph follows the routing.** Forward and backward are captured once
  and replayed on 3 new batches. Output and every gradient equal eager on
  those batches. Only the shapes are baked in.

```bash
torchrun --standalone --nproc-per-node 4 -m tools.check_drop_and_pad \
    --tensor-model-parallel-size 1 --expert-model-parallel-size 2
```

```
world=4 tp=1 ep=2 capacity_factor=1.0 dp=4 edp=2

rank 1 [ok] router masks match the per-expert reference (2 sizes x 4 factors x 2 policies x pad/no pad)
rank 1 [ok] drop-only layer equals the per-token reference (TP = EP = 1)  (rel err 2.0e-07)
rank 1        sequential capacity 32 per expert of 128 tokens: 10/256 routed slots dropped, 10 padding rows
rank 1 [ok] sequential drop-and-pad equals drop-only  (max rel err 1.2e-07 in E4 dfc1.bias)
rank 1 [ok] sequential drop-and-pad at EP = 2 equals EP = 1  (max rel err 3.3e-07 in E6 dfc1.weight)
rank 1 [ok] sequential capacity = all tokens: drop-and-pad equals dropless  (max rel err 3.3e-07 in E6 dfc2.weight)
...
rank 1 [ok] grouped    bf16 drop-and-pad forward + backward never syncs with the host
rank 1 [ok] grouped    bf16 dropless does sync (the check can fail)  (called a synchronizing CUDA operation)
rank 1 [ok] grouped    bf16 CUDA graph replayed on 3 new batches equals eager  (max rel err 0.0e+00 in output)
...

PASS
```

It passes on 4 GPUs at TP×EP = 1×2, 2×2, 1×4, 2×1, 4×1 and 1×1, and at
factors 0.5 and 1.5. The fp32 comparisons agree within 5.1e-7. The graph is
bit-identical to eager. [Phase 5](#phase-5--the-all-to-all-token-dispatcher)'s `check_moe_layer` still passes, so the
dropless path is unchanged.

Six mutants are each caught:
* permutation 2 reshaped in the wrong order: the EP = 1 comparison is off by
  230%;
* padding rows given probability 1: drop-and-pad no longer equals drop-only;
* the TP reduce-scatter skipped: the shapes no longer match;
* a `.item()` in the padded dispatch: the capture fails;
* the drop policy ignoring the probabilities: the router-mask check;
* the router not dropping, so the dispatcher truncates by position: drop-and-pad
  no longer equals drop-only.

### End to end

`train.train` on wikitext-2: 4 layers, d_model 512, 8 experts, top-2, bf16,
grouped GEMM, `--grad-sync-impl coalesced --fused-optimizer`, dropout 0,
100 steps, 4 GPUs. Throughput is the mean of the last 80 steps:

| Layout | Mode | Loss at step 100 | tok/s |
|---|---|---|---|
| TP 2 + SP, EP 2 | dropless, eager | 7.0074 | 158k |
| | drop-and-pad F = 1, eager | 7.0276 | 169k |
| | drop-and-pad F = 1, `--cuda-graph` | 7.0276 | **365k** |
| TP 1, EP 4 | dropless, eager | 6.8794 | 378k |
| | drop-and-pad F = 1, eager | 6.8950 | 403k |
| | drop-and-pad F = 1, `--cuda-graph` | 6.8950 | **675k** |
| | drop-and-pad, `--cuda-graph --moe-compile-routing` | 6.8925 | **712k** |

* **The graph changes nothing numerically.** Every logged loss and aux value
  of the graphed run equals the eager run's, digit for digit, in both
  layouts. The [phase 8](#phase-8--verification-checkpointing-and-logging) final consistency check passes in every run.
* **Most of the speed-up is the graph, not the padding.** Drop-and-pad alone,
  eager, gains about 7% over dropless: the host sync is gone, but the
  launches remain. Capturing the step is what doubles throughput at TP 2,
  EP 2. On this small model the step is launch-bound, as it was in
  [Optimization 5](optimization5-CudaGraphs.md).
* **Dropping costs a little.** At F = 1, the loss at step 100 is 0.02 higher
  than dropless in both layouts. Peak memory is about the same: drop-and-pad
  is 1–4% lower.

```bash
torchrun --standalone --nproc-per-node 4 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel --expert-model-parallel-size 2 \
    --moe-token-dispatcher-type alltoall --num-moe-experts 8 --moe-router-topk 2 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 --dropout 0.0 \
    --num-steps 100 --batch-size 8 --seq-len 256 --moe-grouped-gemm \
    --grad-sync-impl coalesced --fused-optimizer \
    --moe-expert-capacity-factor 1.0 --moe-pad-expert-input-to-capacity --cuda-graph
```

Not covered: PP. `--cuda-graph` still needs PP = 1, because the pipeline
schedule is not captured.

---

# Background: chapter 6

Everything below is chapter 6, unchanged: the all-gather dispatcher that made
MoE compose with sequence parallelism, the grouped-GEMM expert bank, and the
five optimization reports. The all-gather dispatcher remains the default
(`--moe-token-dispatcher-type allgather`) and is what runs when EP = 1.

- [What changed vs. chapter 5](#what-changed-vs-chapter-5)
- [Part 1 — The problem: MoE and sequence parallelism disagree](#part-1--the-problem-moe-and-sequence-parallelism-disagree)
- [Part 2 — The fix: the all-gather dispatcher](#part-2--the-fix-the-all-gather-dispatcher)
- [Part 3 — A forward pass, in shapes](#part-3--a-forward-pass-in-shapes)
- [Part 4 — Getting the backward pass right](#part-4--getting-the-backward-pass-right)
- [Part 5 — Why it does not deadlock](#part-5--why-it-does-not-deadlock)
- [Part 6 — Grouped GEMM: the expert loop becomes two kernels](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)
- [Part 7 — How to run](#part-7--how-to-run)
- [Optimizations](#optimizations)

## Optimizations

Five companion reports profile this code and make it faster. Each one is a
self-contained investigation — what was measured, what the measurement got
wrong, and what fixed it.

| | report | what it found | result |
| --- | --- | --- | --- |
| 1 | [**SegmentBroadcast**](optimization1-SegmentBroadcast.md) | `--moe-grouped-gemm` was a **1.7x regression**, not a win: the per-expert bias gather's autograd-derived backward (`indexing_backward_kernel`) was taking 114 ms a step, 55% of all GPU time. Telling autograd the index is sorted turns it into a segment sum. | 283k → **586k tok/s** |
| 2 | [**A Triton kernel for the segment sum**](optimization2-TritonKernelSegmentBroadcast.md) | `torch.segment_reduce` was still **96x off the memory-bandwidth floor**, because it parallelises over the 4096 output elements rather than the 65536 rows. Two Triton kernels parallelise over rows instead. Doubles as a from-scratch Triton tutorial. | 573k → **701k tok/s** |
| 3 | [**Gradient sync**](optimization3-GradientSync.md) | `sync_gradients` issued **90 separate NCCL collectives a step**, one per parameter tensor, whose cost is flat in message size and independent of batch size. Coalescing them into 2, flattening those into 25 MiB buckets and firing the buckets from autograd hooks takes the sync from 2.55 ms to 0.40 ms and hides 48% of it inside backward. Then the largest win turns out to be three lines switching AdamW to its fused kernel. | batch 8: 139k → **166k tok/s** |
| 4 | [**Compiled routing**](optimization4-CompiledRouting.md) | The router, the TP routing sync and dispatch/combine launched **232 tiny kernels a step** in the forward pass for 3 ms of GPU work, and `masked_select` in `combine` hid a host sync that blocked the CPU for ~650 µs per layer. `--moe-compile-routing` restates each stage as a pure function and fuses it with `torch.compile`; an index-based gather replaces the `masked_select`. | batch 8: 134k → **143k tok/s** |
| 5 | [**CUDA graphs**](optimization5-CudaGraphs.md) | A batch-8 step still issued **~950 kernel launches**: 30 ms of CPU to queue 10 ms of GPU work. `--cuda-graph` captures forward, loss and backward once and replays them with a single launch per step. No fixed expert capacity is needed, because grouped GEMM plus compiled routing already makes every MoE shape static. Doubles as an introduction to warmup, capture and replay. | batch 8: 176k → **370k tok/s** |

All five are pure performance changes: loss curves agree to four decimal places
across every variant, the two optional flags in report 3 aside — those change
the arithmetic of the optimizer update rather than the gradients, and move the
loss in the fourth decimal. Between them they also make four methodological points
worth more than the speedups — an NVTX range measures CPU time and will flatter
any change that reduces kernel launches; rising GPU utilisation is a ratio and
is not evidence of a speedup; when autograd derives a backward, it derives a
general one; and a change can be real, correctly measured, and still worth
nothing, because CPU work is free whenever the GPU is the bottleneck. Report 5
is the clearest case of the last point: the same CUDA graph that doubles
throughput at batch 8 is worth 1.2% at batch 128, where the GPU was already
busy 97% of the step.

---

## What changed vs. chapter 5

Chapter 5 built a mixture of experts (router → dispatch → experts → combine) that
worked under data, tensor, and pipeline parallelism — but **explicitly refused to
run with sequence parallelism**. The trainer raised:

> `--num-moe-experts is not supported together with --sequence-parallel`

This chapter removes that restriction. MoE now composes with **sequence
parallelism (SP)** via an **all-gather token dispatcher**, the same strategy
Megatron uses (`MoEAllGatherTokenDispatcher`).

| Area | Chapter 5 | Chapter 6 |
| --- | --- | --- |
| SP + MoE | hard error at startup | **supported** |
| [`model/moe/moe_layer.py`](model/moe/moe_layer.py) | flatten → route → experts → combine | **+ all-gather the sequence shards in, scatter back out** |
| [`model/moe/experts.py`](model/moe/experts.py) | Python loop over per-expert MLPs | **+ optional grouped GEMM over the whole bank** (`--moe-grouped-gemm`) |
| [`train/train.py`](train/train.py) | guard rejecting `--sequence-parallel` with MoE | guard removed |
| Everything else (router, permute/unpermute, aux loss) | — | **unchanged** |

The router, the permute/unpermute math, and the load-balancing aux loss are all
exactly as they were in chapter 5. Two things are new, and they are independent:

1. the pair of collectives that wrap the layer, which is what lets MoE compose
   with sequence parallelism ([Parts 1–5](#part-1--the-problem-moe-and-sequence-parallelism-disagree));
2. a **grouped GEMM** expert implementation that computes the same function in
   two kernels instead of a Python loop ([Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)).

---

## Part 1 — The problem: MoE and sequence parallelism disagree

**Sequence parallelism** shards the activation along the *sequence* dimension
across the tensor-parallel (TP) group. Between transformer blocks each of the
`tp` ranks holds a different `(batch, seq/tp, d_model)` **slice** of the tokens.
This is what makes SP valuable: the LayerNorms and the residual stream — the
parts that are otherwise *replicated* under plain TP — now cost `1/tp` the
activation memory.

The dense MLP already copes with this (see [`model/mlp.py`](model/mlp.py)): it
**all-gathers** the sequence so `fc1` sees whole tokens, then **reduce-scatters**
`fc2`'s output back to a shard. Attention does the same.

MoE cannot reuse that trick directly, for two reasons:

1. **Routing is data-dependent.** Each expert ends in a row-parallel all-reduce
   whose size is *the number of tokens that expert received this step*. If every
   TP rank routes a **different** sequence shard, the per-expert token counts
   disagree across ranks — so the ranks post mismatched collectives and NCCL
   **deadlocks** (see [Part 5](#part-5--why-it-does-not-deadlock)).
2. **Experts must see whole tokens.** An expert is a full-width FFN on
   `d_model`; a token cannot be split across ranks and still be routed and
   combined correctly.

So MoE wants the **whole token set on every rank** — exactly what SP took away.

---

## Part 2 — The fix: the all-gather dispatcher

The fix is to bracket the MoE computation with two sequence collectives, so the
experts run on the full token set and the layer still returns a sequence shard:

```
   (B, S/tp, D) shard
        │  all-gather along sequence          ◄── every rank now holds ALL tokens
        ▼
   (B, S, D) full          route → dispatch → experts → combine   (identical on every rank)
        │  scatter (split) along sequence      ◄── back to this rank's slice
        ▼
   (B, S/tp, D) shard
```

That is the entirety of the change, in
[`MoELayer.forward`](model/moe/moe_layer.py):

```python
if sequence_parallel:
    hidden_states = gather_from_sequence_parallel_region(
        hidden_states, tensor_parallel_output_grad=False
    )

# ... flatten → router → dispatch → experts → combine (all unchanged) ...

if sequence_parallel:
    output = scatter_to_sequence_parallel_region(output)
```

Because the gather reconstructs the **full sequence** on every rank, the MoE body
sees *exactly* the input it saw in chapter 5's non-SP path — so router,
dispatcher, and experts need no changes at all. The interesting part is entirely
in the two collectives and their gradients.

> **Cost.** Like Megatron's all-gather dispatcher, every rank still runs all
> experts on all tokens (each expert is TP-sharded on its FFN hidden size), so SP
> does **not** reduce the expert FLOPs. What it buys is smaller activations for
> the *rest* of the block (attention, norms, the residual stream) — the usual SP
> win — while keeping MoE exact. The compute-saving alternative (an All-to-All
> that also shards tokens across experts) is **expert parallelism**, the next
> feature on the roadmap.

---

## Part 3 — A forward pass, in shapes

Take `tp = 2` (so a 2-way TP/SP group), `batch B = 1`, `seq S = 4`,
`d_model D = 4`, `E = 3` experts, top-`k = 2`.

Between blocks the sequence is split across the two ranks:

```
rank 0 holds tokens   t0 t1        →  hidden_states = (1, 2, 4)
rank 1 holds tokens   t2 t3        →  hidden_states = (1, 2, 4)
```

**All-gather along sequence** — every rank now holds the whole sequence
(identical on both ranks):

```
rank 0:  t0 t1 t2 t3               →  (1, 4, 4)
rank 1:  t0 t1 t2 t3               →  (1, 4, 4)
```

From here it is the ordinary chapter-5 MoE on 4 tokens: the router (replicated
gate) produces identical routing on both ranks, the dispatcher permutes tokens
into per-expert blocks, each expert runs its TP-sharded FFN (ending in an
all-reduce over TP), and combine scatters the weighted outputs back:

```
combine output:  t0 t1 t2 t3       →  (1, 4, 4)   identical on both ranks
```

**Scatter (split) along sequence** — hand each rank back its own slice:

```
rank 0:  t0 t1                     →  (1, 2, 4)
rank 1:  t2 t3                     →  (1, 2, 4)
```

The layer took a `(1, 2, 4)` shard and returned a `(1, 2, 4)` shard, so it drops
straight into the residual stream between the (sequence-sharded) attention and
the next block — no other code in the block changes.

---

## Part 4 — Getting the backward pass right

The two collectives are `autograd.Function`s, so their backward passes are the
transpose of their forward. The subtle part is choosing the *right* transpose,
because a wrong choice silently scales the gradient by `tp` instead of erroring.

**Output side — `scatter_to_sequence_parallel_region`.** Forward splits the
(replicated) full-sequence output into shards; backward **all-gathers** the shard
gradients back into the full-sequence gradient. Standard.

**Input side — `gather_from_sequence_parallel_region(..., tensor_parallel_output_grad=False)`.**
This is the one to get right. The gather's backward must turn the full-sequence
gradient back into a shard. It has two options:

| `tensor_parallel_output_grad` | gather backward | correct here? |
| --- | --- | --- |
| `True` (the dense-MLP default) | reduce-scatter (**sum** across TP, then split) | ✗ double-counts |
| `False` | split only | ✓ |

Why `False`? Walk the gradient that arrives at the gather's output. The experts'
`fc1` runs with `sequence_parallel=False`, so its
`copy_to_tensor_model_parallel_region` **already all-reduces the input gradient
across the TP group** in backward. By the time the gradient reaches the gather it
is therefore the *full, already-summed* gradient of the whole token set,
identical on every rank. We only want this rank's slice of it — a plain **split**.
Reduce-scattering would sum it a second time and inflate the gradient by a factor
of `tp`.

Contrast the dense MLP, which uses the default `True`: its `fc1` runs with
`sequence_parallel=True` and does *not* all-reduce, so the gradient reaching its
gather is a per-rank partial that genuinely needs the reduce-scatter. Same
collective, opposite setting — because the experts reduce inside `fc2`/`fc1`
while the dense MLP defers the reduce to the boundary.

The upshot: forward numerics are identical to the non-SP MoE, and the gradient
w.r.t. the sharded input is exactly this rank's slice of the true full gradient.

---

## Part 5 — Why it does not deadlock

The failure mode chapter 5 was avoiding is a **collective-size mismatch**. Each
`ExpertMLP.fc2` is row-parallel and finishes with an all-reduce across the TP
group; the tensor being reduced has one row per token that expert received. For
the `tp` ranks to post *compatible* all-reduces, they must agree on
`tokens_per_expert` — the per-expert token counts.

The all-gather guarantees that agreement for free: after the gather **every rank
holds the identical full token set**, so the (replicated, fp32) router produces
identical logits → identical top-k → identical `routing_map` → identical
`tokens_per_expert`. Every expert's all-reduce is the same size on every rank, so
they line up and complete.

As a belt-and-braces measure the layer still calls `_sync_routing_across_tp`,
which broadcasts the routing decision from the group's first rank to absorb any
last-bit bf16 drift between GPUs (a single near-tie in the top-k is enough to
send one token to a different expert on one rank). With `--dropout 0.0` the
activations stay bit-identical across the group too.

---

## Part 6 — Grouped GEMM: the expert loop becomes two kernels

Everything above is about *correctness*. This part is about *speed*, and it is
motivated by a profile rather than by a deadlock.

### The problem, from a trace

Profile the SP + MoE run from [Part 7](#part-7--how-to-run) with
`nsys profile -t cuda,nvtx,cublas` and the NVTX ranges in
[`model/nvtx.py`](model/nvtx.py) spell out where a step goes. On 4×H100 with
`tp=2`, 4 layers, 8 experts, batch 8, seq 256, a steady-state step looked like
this:

| Phase | CPU wall | GPU work | Kernels |
| --- | --- | --- | --- |
| `forward` | 28.1 ms | 4.6 ms | 757 |
| `backward` | 34.5 ms | 5.8 ms | 941 |
| `grad-sync` | 10.1 ms | 2.5 ms | 386 |
| `optimizer` | 3.2 ms | 1.9 ms | 26 |
| **step** | **77.6 ms** | **14.6 ms busy (19%)** | **2110** |

The GPU was idle 81% of the time and the *median kernel ran for 3.1 µs* — less
than it costs to launch one. The job was **launch-bound**, and the single
biggest contributor was `Experts.forward`: 3.58 ms of CPU per layer to produce
0.26 ms of GPU work.

The give-away is in the NVTX labels, which carry each expert's token count:

```
expert 2 (   3 tokens)  ->  503 us of CPU
expert 4 (1234 tokens)  ->  455 us of CPU
```

**An expert with 3 tokens cost more than an expert with 1234.** Across five
steps the correlation between an expert's token count and its CPU time was only
+0.27. The cost was not the matmul — after TP sharding an average expert's `fc1`
is a `(512×512) @ (512×512)` GEMM, a couple of microseconds of H100 — it was
*per-invocation Python and dispatch overhead*, paid 8 times per layer no matter
how little work each call did.

### The fix

`torch.nn.functional.grouped_mm` is a batched GEMM that shares the weight
*shape* across groups but lets each group have a different number of rows. That
is exactly the shape of the expert problem, so the whole bank becomes one call.

[`GroupedExperts`](model/moe/experts.py) stores the same numbers as
[`Experts`](model/moe/experts.py), only **stacked** along a leading expert
dimension:

| | `Experts` (loop) | `GroupedExperts` |
| --- | --- | --- |
| `fc1` weight | `num_experts` × `(ffn/tp, d_model)` | one `(E, ffn/tp, d_model)` |
| `fc2` weight | `num_experts` × `(d_model, ffn/tp)` | one `(E, d_model, ffn/tp)` |
| parameter tensors per layer | `4 × num_experts` = 32 | **4** |

and the forward reduces to:

```python
# cumulative row counts = the group boundaries; stays on the device
offs = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

x = copy_to_tensor_model_parallel_region(permuted_tokens)   # 1 bwd all-reduce
h = grouped_mm(x, self.fc1_weight.transpose(-2, -1), offs=offs)
h = self.act(h + broadcast_bias(self.fc1_bias, row_expert, offs))
out = grouped_mm(h, self.fc2_weight.transpose(-2, -1), offs=offs)
out = reduce_from_tensor_model_parallel_region(out)          # 1 fwd all-reduce
out = out + broadcast_bias(self.fc2_bias, row_expert, offs)
```

Because the dispatcher already hands over tokens **sorted by expert**, the
cumulative counts *are* the group boundaries — no extra data movement is needed
to set this up.

Three separate wins fall out, and each is visible on a timeline:

1. **Kernel count.** ~9 kernels per expert (72 per layer) become ~5 for the
   whole bank.
2. **Collectives.** Every `ExpertMLP.fc2` was a `RowParallelLinear` ending in
   its own all-reduce, so the forward posted **8 collectives per layer**; the
   bank now reduces **once**. The same collapse happens in backward, where
   `fc1`'s `copy_to_tensor_model_parallel_region` all-reduces the input
   gradient. And since 128 of the model's 180 parameter tensors were expert
   weights, stacking them takes `grad-sync` from **202 all-reduces to ~106**
   without touching `sync_gradients` at all.
3. **No device→host sync.** The loop needed `tokens_per_expert.tolist()` to
   slice the groups, which blocks the CPU until the router's kernels retire.
   `offs` is computed and consumed on the device, so that stall is gone.

### A worked example: one forward pass through the bank

Carry [Part 3](#part-3--a-forward-pass-in-shapes)'s example forward — `tp = 2`,
four tokens, `E = 3` experts, top-`k = 2` — but widen `d_model` to 8 with
`--moe-ffn-hidden-size 16`, so `ffn/tp = 8`. Those widths are not arbitrary:
`grouped_mm` wants 16-byte-aligned strides on the last two dims of both operands,
which for a 2-byte dtype means `d_model` and `ffn/tp` must be multiples of 8.
`_grouped_mm_dtype` checks exactly this and falls back to the loop when it fails.

Say the router picked these experts:

```
routing_map        e0  e1  e2            t0 -> experts 0, 2
    t0         [    1   0   1   ]        t1 -> experts 0, 1
    t1         [    1   1   0   ]        t2 -> experts 1, 2
    t2         [    0   1   1   ]        t3 -> experts 0, 1
    t3         [    1   1   0   ]
               ------------------
tokens_per_expert   3   3   2            sum = num_tokens x topk = 8
```

**What the dispatcher hands over.** `permute` transposes the map to expert-major
order and does a *stable* descending argsort of the flattened mask, which lists
every selected `(expert, token)` slot grouped by expert:

```
permuted row:    0    1    2  |   3    4    5  |   6    7
source token:   t0   t1   t3  |  t1   t2   t3  |  t0   t2
owning expert:  └──── e0 ────┘  └──── e1 ────┘  └── e2 ──┘
```

`permuted_tokens` is `(8, 8)`. Rows are **duplicated**, not split — `t1` appears
at row 1 and again at row 3, once per expert that selected it — and `combine`
sums those two results later, weighted by the router probabilities.

**Counts become group boundaries.** `offs = cumsum([3, 3, 2]) = [3, 6, 8]`, read
as "expert 0's rows end at 3, expert 1's at 6, expert 2's at 8". The inverse
question — *which expert owns row `i`?* — is answered by
`searchsorted(offs, arange(8), right=True)`, which counts how many offsets are
`≤ i`:

```
row i:         0  1  2  3  4  5  6  7
row_expert:    0  0  0  1  1  1  2  2
```

`right=True` is what makes **empty experts** work. With counts `[3, 0, 5]` the
offsets are `[3, 3, 8]`, so row 3 sees two offsets `≤ 3` and maps to expert 2,
correctly skipping the expert that got nothing; a left-search would have handed
it to the empty expert 1. Both of these are device-side tensor ops, which is the
third win above.

**The two grouped GEMMs.** `fc1_weight` is `(E, ffn/tp, d_model) = (3, 8, 8)`,
stored `nn.Linear`-style, and the `.transpose(-2, -1)` presents it as
`(E, K, N)`, which is the layout `grouped_mm` wants. The call then computes, in
one kernel:

```
h[0:3] = x[0:3] @ fc1_weight[0].T      # expert 0, 3 rows
h[3:6] = x[3:6] @ fc1_weight[1].T      # expert 1, 3 rows
h[6:8] = x[6:8] @ fc1_weight[2].T      # expert 2, 2 rows
```

The mental model is a **block-diagonal matmul that never materializes the
block-diagonal matrix** — logically `blockdiag(x₀, x₁, x₂) @ stack(W₀ᵀ, W₁ᵀ, W₂ᵀ)`,
but the kernel just consults `offs` to pick which weight tile to load for a given
range of output rows. This is also why `torch.bmm` cannot do the job: `bmm`
requires every batch element to have the *same* row count, whereas here the
counts are jagged and change every step with the routing. The only thing shared
across experts is `K` and `N`.

The per-expert bias is then gathered one row per token, expanding `(3, 8)` into
`(8, 8)` as `[b₀, b₀, b₀, b₁, b₁, b₁, b₂, b₂]`, which is exactly what
`F.linear`'s bias would have added. (`broadcast_bias` is a thin autograd wrapper
around that gather; the forward is just `bias[row_expert]` and the interesting
part is its backward — see the next section.) GELU is elementwise, so it needs no
offsets at all. `fc2` then reuses the *same* `offs` — row `i` still belongs to
the same expert — and brings the rows back to `d_model` width.

**Finishing.** `fc2`'s output is a **partial sum**: the contraction dimension is
`ffn`, which is TP-sharded, so this rank only summed over its own 8 of the 16
columns. One all-reduce completes it for the whole bank, where the loop posted
one per expert. Only then is `fc2`'s bias broadcast in, for the reason in the
next section.

The `(8, 8)` result goes back to `combine`, which weights each row by its router
probability and scatter-adds it to its source token, so `t1` ends up with
`p₁,₀ · row₁ + p₁,₁ · row₃` and the layer returns `(4, 8)`.

### Five details that are easy to get wrong

**The bias.** `grouped_mm` advertises a `bias` argument but rejects it
(*"Bias tensor provided, but it is not supported yet"*). Our biases are also
*per-expert*, which is not what that argument would mean anyway. So we gather one
bias row per token, deriving each row's owning expert on-device with a
`searchsorted` over `offs` — which is also correct for experts that received
zero tokens.

**The bias gather's *backward*.** This one cost more than everything grouped
GEMM saved, and it is worth dwelling on because nothing about the forward hints
at it. `bias[row_expert]` is a plain gather, and autograd infers the obvious
reverse: an accumulating scatter. It picks `indexing_backward_kernel`, which
sorts the indices before reducing — a sensible choice for an arbitrary index,
and a terrible one here, where `num_rows / num_experts` ≈ 8192 rows all land on
the same slot. A batch-128 profile showed it running 8 times per step for
**114 ms, 55% of the step's entire GPU time**, which made `--moe-grouped-gemm`
*slower* end-to-end (283k tok/s) than the Python loop it replaced (476k tok/s).

But `row_expert` is not arbitrary: the dispatcher sorted the tokens by expert,
so it is **non-decreasing** and the run boundaries are already sitting in `offs`.
That makes the forward a segment broadcast and the backward a segment sum — one
linear pass, no sort, no atomic contention. A three-line
`torch.autograd.Function` ([`_SegmentBroadcast`](model/moe/experts.py)) says so:

```python
@staticmethod
def backward(ctx, grad_out):
    row_expert, offs = ctx.saved_tensors
    summed = segment_sum(grad_out, row_expert, offs, ctx.num_experts,
                         backend=ctx.backend)
    return summed.to(grad_out.dtype), None, None, None
```

7.7x faster at 65536 rows, and the gap widens with batch size because
`indexing_backward`'s cost tracks the duplicate count. Accumulating in fp32 is a
free bonus — summing thousands of bf16 values in bf16 had left the bias gradient
~19% off a float64 reference, and this lands within 0.3%.

The general lesson: a cheap forward can hide an expensive backward, and the
NVTX range will not show it, because the launch is cheap either way.

**Which segment sum.** [`model/moe/segment_sum.py`](model/moe/segment_sum.py)
holds three, chosen with `--moe-segment-sum-backend`. `torch` is
`torch.segment_reduce`; it parallelises over *output* elements, of which there
are only `num_experts * d_model`, so it streams at a flat 35 GB/s on hardware
that can do 3350. The two Triton kernels parallelise over rows instead and run
~39x faster — end to end, 573k → 701k tok/s. The default is `triton_split`,
which is bitwise reproducible where `triton_atomic` is marginally quicker but
not; both fall back to `torch` on CPU, on a build without Triton, or anywhere
the grouped GEMM itself falls back.
[Optimization 2](optimization2-TritonKernelSegmentBroadcast.md) derives both
kernels from scratch.

**Where `fc2`'s bias goes.** It is **replicated** across the TP group, so it
must be added *after* the all-reduce, exactly as `RowParallelLinear` does.
Adding it before would scale it by `tp`.

**Autocast does not apply.** Unlike `F.linear`, `grouped_mm` is not registered
with autocast and accepts only bfloat16 (on SM ≥ 80). It will not cast for us,
so `GroupedExperts` resolves the autocast dtype itself and casts explicitly. On
CPU, on pre-Ampere GPUs, under `--no-amp`, or on a torch without `grouped_mm`,
it falls back to a per-expert loop over the same stacked weights and prints a
one-line notice — the model still trains, it just gives up the win.

**Compact inputs, not padded ones.** `grouped_mm` only writes rows below
`offs[-1]`; anything past that is left uninitialized, in the output *and* in the
input gradient it computes during backward. Here `offs[-1]` equals the row count
exactly — the dispatcher emits `num_tokens × topk` rows and every one is
routed — so the input is compact and there is no tail to worry about. A
capacity-padded dispatcher (which is what expert parallelism will bring) would
have to mask those rows before consuming them.

### Checking it

The swap is only a performance change if both paths compute the same function,
so [`tools/check_grouped_experts.py`](tools/check_grouped_experts.py) builds
both from one seed — the stacked weights come out bit-identical to the
per-expert ones — and compares them against an **fp32 sequential reference**
rather than against each other, since both fast paths run in bf16 and last-bit
disagreement is expected. The bias gradients get their own rows, because the
grouped path does not get them from a GEMM but from the segment sum above — a
different reduction, in a different accumulation dtype. It also asserts a
zero-token expert receives exactly zero gradient for *all three* of its tensors
(the empty segment is the case a segment sum is most likely to get wrong), and
times the two.

```bash
python -m tools.check_grouped_experts                       # math only
torchrun --standalone --nproc-per-node 2 \
    -m tools.check_grouped_experts --tensor-model-parallel-size 2   # + collectives
```

On 4×H100 with `tp=2`, 8 experts, 65536 routed rows:

```
[ok] stacked weights are bit-identical to the per-expert weights
tokens per expert: [0, 3, 12946, 4811, 15954, 15898, 5633, 10291]

=== error vs the fp32 sequential reference (bf16 autocast) ===
quantity                  sequential       grouped
output                      4.76e-03      5.26e-03   [ok]
d(input)                    4.26e-03      4.26e-03   [ok]
d(fc1_weight)               5.79e-03      5.33e-03   [ok]
d(fc1_bias)                 4.79e-03      5.12e-03   [ok]
d(fc2_bias)                 0.00e+00      3.37e-06   [ok]

zero-token expert 0 weight-grad   max = 0.000e+00 [ok]
zero-token expert 0 fc1-bias-grad max = 0.000e+00 [ok]
zero-token expert 0 fc2-bias-grad max = 0.000e+00 [ok]

  sequential loop :    4.75 ms
  grouped GEMM    :    0.85 ms   (5.60x faster)
```

Grouped is no further from fp32 than sequential is, so this is a pure
performance change. End to end at batch 128 on 4×H100 the loss curves agree to
four decimals, and the bias-gather backward is the difference between a win and
a regression:

| step | sequential | grouped (raw gather) | grouped |
| --- | --- | --- | --- |
| 4 | 11.0009 | 11.0008 | 11.0008 |
| 8 | 10.8044 | 10.8043 | 10.8044 |
| 12 | 10.4968 | 10.4966 | 10.4967 |
| 16 | 10.1951 | 10.1951 | 10.1951 |
| **throughput** | **476k tok/s** | **283k tok/s** | **586k tok/s** |

> **Note.** The stacked layout changes state-dict keys
> (`experts.local_experts.3.fc1.weight` becomes a slice of `experts.fc1_weight`),
> so checkpoints are not interchangeable between the two modes. It also means one
> module now holds column-parallel, row-parallel, *and* replicated tensors at
> once, which the startup consistency check in
> [`train/distributed.py`](train/distributed.py) used to infer from the module
> type — so the TP shards now carry a `tensor_model_parallel` marker and the
> check honours it.

---

## Part 7 — How to run

```bash
pip install -r requirements.txt
```

### MoE + tensor + sequence parallelism (the new path)

`--sequence-parallel` requires `--tensor-model-parallel-size > 1`, and `--seq-len`
must be divisible by the TP size (so the sequence shards evenly). On a 4-GPU node
with `tp = 2` this gives `tp = 2 × dp = 2`:

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256 \
    --moe-grouped-gemm
```

Drop `--moe-grouped-gemm` to get the sequential per-expert loop back; the two
train the same model, so it is a fair A/B for a profile. Everything from chapter
5 still works too — drop `--sequence-parallel` for plain TP, add
`--pipeline-model-parallel-size` for pipelines, omit `--num-moe-experts` for a
dense model.

The startup banner tells you which expert path is live:

```
MoE: 8 experts, top-2, every 1 layer(s), aux_loss_coeff=0.01, experts=grouped GEMM
```

### The fastest configuration

With every optimization on, forward and backward run as one CUDA graph
([Optimization 5](optimization5-CudaGraphs.md)). The graph needs grouped GEMM,
compiled routing, dropout 0, and a gradient sync that does not fire from
autograd hooks:

```bash
torchrun --standalone --nproc_per_node=4 -m train.train \
    --tensor-model-parallel-size 2 --sequence-parallel \
    --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
    --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
    --num-steps 500 --batch-size 8 --seq-len 256 \
    --moe-grouped-gemm --moe-compile-routing \
    --grad-sync-impl coalesced --fused-optimizer --cuda-graph
```

**Key flags**

| Flag | Meaning | Default |
| --- | --- | --- |
| `--sequence-parallel` | shard activations along sequence inside each TP group (needs TP > 1) | off |
| `--num-moe-experts` | experts per MoE layer (omit ⇒ dense model) | `None` |
| `--moe-router-topk` | experts each token is routed to | `2` |
| `--moe-ffn-hidden-size` | per-expert FFN width | `--d-ff` |
| `--moe-router-score-function` | `softmax` or `sigmoid` | `softmax` |
| `--moe-aux-loss-coeff` | load-balancing loss weight (`0` disables) | `1e-2` |
| `--moe-layer-freq` | `1`=all layers MoE; `N`=every Nth | `1` |
| `--moe-grouped-gemm` | run the expert bank as two grouped GEMMs instead of a Python loop ([Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)) | off |
| `--moe-segment-sum-backend` | `torch`, `triton_split` or `triton_atomic` for the per-expert bias gradient ([Optimization 2](optimization2-TritonKernelSegmentBroadcast.md)) | `triton_split` |
| `--grad-sync-impl` | how the data-parallel gradient all-reduce is issued: `serial`, `coalesced`, `bucketed`, `bucketed-views`, `overlapped`, `fused` ([Optimization 3](optimization3-GradientSync.md)) | `serial` |
| `--fused-optimizer` | AdamW's fused CUDA kernel instead of the foreach path ([Optimization 3](optimization3-GradientSync.md)) | off |
| `--moe-compile-routing` | `torch.compile` the router, routing sync and dispatch/combine ([Optimization 4](optimization4-CompiledRouting.md)) | off |
| `--cuda-graph` | capture forward + loss + backward as one CUDA graph and replay it every step ([Optimization 5](optimization5-CudaGraphs.md)) | off |
| `--cuda-graph-warmup-steps` | eager steps before the capture | `3` |

### On the cluster

Use the [`cog`](cli-guide.md) CLI to run on Slurm. These nodes have 4 GPUs each,
so request a full node and launch through the environment's Python:

```bash
cog submit --repo "$(pwd)" --run-name ch6-sp-moe \
  --command '"$VIRTUAL_ENV/bin/python" -m torch.distributed.run --standalone --nproc-per-node 4 \
      -m train.train --tensor-model-parallel-size 2 --sequence-parallel \
      --num-moe-experts 8 --moe-router-topk 2 --dropout 0.0 \
      --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
      --num-steps 40 --batch-size 8 --seq-len 256 --log-every 10' \
  --gpus 4 --nodes 1 --ntasks-per-node 1 --time 00:20:00 --partition batch
```

A healthy run: the loss falls from ≈ `ln(vocab)` and the logged `aux` metric
stays near **1.0** (balanced routing) — identical behavior to the non-SP MoE,
which is the point.

---

## Where this led

Chapter 6 added sequence parallelism (the all-gather dispatcher, Parts 1–5) and
grouped GEMM ([Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels)). Expert parallelism, the third feature on its roadmap,
is this chapter: see [the phases](#the-phases) at the top. The `offs[-1]`
masking caveat in [Part 6](#part-6--grouped-gemm-the-expert-loop-becomes-two-kernels) was expected to come back with capacity padding; in
[phase 10](#phase-10--drop-and-pad-and-cuda-graphs) the padding rows are
counted rows with probability 0, so it doesn't.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/transformer/moe/{moe_layer,token_dispatcher,experts}.py`),
explained in [Megatron — MoE implementation](Megatron-MOE-Implementation.md).
