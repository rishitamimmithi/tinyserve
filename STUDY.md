# STUDY.md

## Phase 1 — GPT-2 from scratch

**What was built (file by file)**
- `tinyserve/model/gpt2.py`: the whole model. `LayerNorm`, `gelu_new`, `Linear`, `Attention`, `MLP`, `Block`, `GPT2`, and `load_gpt2`, which downloads the Hugging Face weights and copies them into our modules.
- `tests/test_gpt2_reference.py`: compares our logits with Hugging Face's and checks greedy generation against the golden outputs.
- `tests/golden_gpt2.json`, `bench/golden.py`: the reference outputs and the script that made them.
- `bench/exp_phase1.py`: the thread-count and dtype experiment.

**Data flow.** Token ids -> token embedding + position embedding -> 12 x Block -> final layer norm -> multiply by the embedding matrix again -> one score per vocabulary word at each position (the logits). Inside a Block: `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`.

**Functions to read first:** `Attention.forward` (q/k/v split, heads, causal mask, softmax), `Block.forward` (the residual pattern), `load_gpt2` (how names in the checkpoint map onto our modules).

**Key concept: attention with a causal mask.** Picture a group chat where every message may look back at earlier messages to decide what it means, but never forward. Each token makes a question (q), a label (k) and some content (v). It compares its question with all earlier labels, turns the match scores into weights (softmax), and takes a weighted mix of the contents. The mask sets the scores of future positions to -infinity so their weight becomes 0.

**Interview questions**
1. *Why divide the scores by sqrt(head_dim)?* Dot products grow with dimension; without scaling the softmax saturates and gradients/weights become extremely peaked. Dividing keeps the variance about 1.
2. *Why is the output head tied to the embedding?* GPT-2 reuses the token embedding matrix to turn hidden states back into vocabulary scores. It saves 38M parameters and keeps input and output word geometry consistent.
3. *Why does our code with no cache get slower as the text grows?* Every step re-runs the whole sequence, so generating n tokens costs about n^2/2 token-forwards. The KV cache (Phase 2) fixes this.
4. *Why can our logits differ from HF by ~6e-5 and still be "correct"?* Float32 addition is not associative; different kernels sum in a different order. We check that the argmax tokens match too.
5. *Why did bf16 get slower?* This CPU has no bf16 instructions, so PyTorch converts and falls back to slow paths. bf16 pays off only on hardware that supports it.

**Practice exercise.** Change `Attention.forward` to drop the causal mask and print the logits for the last position of "The capital of France is". Why do they change, and why would that model be useless for generation?

## Phase 2 — KV cache, benchmark harness, performance tuning

**What was built (file by file)**
- `tinyserve/cache/contiguous.py`: `ContiguousKVCache`, one preallocated buffer per request holding the keys and values of every layer. `update()` writes the new tokens' k/v into the next free slots and returns a view of everything stored so far.
- `tinyserve/model/gpt2.py`: `forward` now takes a cache. With a cache you pass only the new tokens, and positions start at `cache.length`. `last_only` skips the 50k-wide output layer for positions you won't sample from. `FastPath` holds measured switches (fused layer norm/GELU, SDPA, skip decode mask); all off is the written-out reference path.
- `tinyserve/engine/generate.py`: `generate_nocache` (baseline) and `generate_cached` (prefill once, then one token per step). Both return a timestamp per token.
- `tinyserve/model/quant.py`: opt-in int8 variant (not used by the engine because it changes outputs).
- `bench/workload.py`: seeded workloads with Poisson or all-at-once arrivals, saved as JSON.
- `bench/runner.py`: replays a workload on a virtual clock for a one-at-a-time FCFS server.
- `bench/metrics.py`: TTFT, TPOT, latency percentiles, throughput.
- `bench/abtest.py`: the interleaved A/B harness used for every experiment.
- `bench/exp_phase2.py`, `bench/profile_phase2.py`, `bench/microbench.py`, `bench/report_phase2.py`: experiments, profiling, machine limits and table generation.

**Data flow.** Workload JSON -> runner takes requests in arrival order -> engine: prefill the prompt (fills the cache and gives the first token) -> decode loop: feed the last token, read all cached k/v, get the next token -> timestamps -> replay on the virtual clock -> metrics -> JSONL + summary JSON -> `report_phase2.py` -> RESULTS_LOG tables.

**Functions to read first:** `Attention.forward` (how the cache plugs in and why the mask uses `tril(diagonal=total - t)`), `_generate_cached` (prefill vs decode), `bench/abtest.interleaved` (how to measure on a noisy machine).

**Key concept 1: the KV cache.** Without it, writing word 100 means re-reading words 1-99 from scratch, like re-reading a whole book every time you write the next sentence. The keys and values of old tokens never change, so we keep them (the cache) and compute only the new token's. One step went from 2.1 s to 34 ms at 1000 tokens of context (`phase2_scaling.json`). The cost is memory: 12 layers x 2 (k and v) x 768 floats x 4 bytes = 72 KB per token for GPT-2 small.

**Key concept 2: decode is memory-bound.** Making one token reads all ~500 MB of weights but does only ~0.25 GFLOP of work: 2 FLOPs for every 4 bytes read. Think of a chef who walks to a far-away pantry for every single ingredient: the walking (memory) dominates, not the cooking (maths). Our decode runs at ~28 ms/token, about 17 GB/s, which is near what this laptop's memory can deliver. Extra threads don't help (2, 4 and 6 threads tie; 8 is slower), and fusing small ops helped only ~25%. The big levers are fewer bytes per token (int8) or cooking for many customers per pantry trip (batching, the next phase).

**Key concept 3: measuring on a noisy machine.** This laptop's speed changed 5x between two runs 2 minutes apart. If you test A for five minutes and then B, you measure the weather, not the code. So every request is run by all candidates back to back in random order, and we compare them in pairs. A copy of the baseline (A/A test) shows how big a "difference" pure noise makes.

**Interview questions (with model answers)**
1. *What does the KV cache store, and why is it correct to reuse it?* The keys and values of every past token at every layer. In a causal model a token's k and v depend only on that token and the tokens before it, so they never change once computed.
2. *Prefill vs decode, what's the difference?* Prefill processes the whole prompt in one pass (many tokens per weight read, compute-bound). Decode makes one token per pass (one token per weight read, memory-bound). They want different optimisations, which is why later phases treat them separately.
3. *Why didn't more threads make decode faster here?* Decode is limited by memory bandwidth, which 2 threads already use up (2, 4 and 6 threads tied; 8 was slower). Extra threads only add synchronisation, and on a hybrid CPU under WSL some threads land on slow efficiency cores, so every barrier waits for the slowest thread.
4. *Why didn't you use int8 when it was 1.6x faster?* It changed the outputs: 0 of 5 greedy outputs matched, and only 73% of top-1 tokens agreed. The project's rule is that optimisations must not change results. The output head was the worst (0.4% agreement) because GPT-2 activations have a few huge outlier dimensions and dynamic quantisation uses one scale for the whole tensor (the LLM.int8() paper's finding).
5. *How do you know a 9% speed-up is real?* Paired, interleaved runs; median and IQR; an A/A control for the noise level; and a rule decided in advance: keep only if the 25th percentile of paired speed-ups is above 1.
6. *Why is TTFT at 0.5 req/s so different from all-at-once?* All-at-once, the later requests wait in a queue behind earlier ones, and that waiting counts in TTFT. At 0.5 req/s the cached server finishes each request (~0.8 s) before the next one arrives, so TTFT is mostly just the prefill time (0.13-0.46 s depending on the run).

**Practice exercise.** In `bench/exp_phase2.py`, add a candidate with 3 threads to the `threads` experiment, run it, and read `faster on` and `q1` in the summary. Compare it with the A/A row: is 3 better than 2, or is the difference inside the noise? (The first thread run without an A/A row said 2 threads was 16% faster; the re-run with one showed a tie. Why does that matter?)

## Phase 3 — Static batching

**What was built (file by file)**
- `tinyserve/model/gpt2.py`: `forward(..., pad=...)` takes the number of left-padding slots per row. Real tokens get positions 0, 1, ... as if alone. `padded_causal_mask` hides padding keys and lets every query see at least itself (so no softmax row is all minus-infinity). `matmul_rows` uses an MKL-packed weight when one exists for exactly this number of rows.
- `tinyserve/model/packed.py`: packs every weight once for chosen row counts (2, 4, 8, 16, 32).
- `tinyserve/cache/contiguous.py`: `RowView` (one request prefills straight into its row of a batched cache) and `keep_rows` (shrink the batch).
- `tinyserve/engine/batch.py`: `generate_batch`, the static batch: prefill all prompts together, then decode one token per row per step until the longest request is done. It records KV slots reserved vs used and row-steps computed vs kept.
- `bench/sim.py`: the server as a generator that yields after every batch, with a virtual clock; batch formation policies fcfs / sjf / fcfs-similar; metrics with "stream" and "batch-return" delivery.
- `bench/lockstep.py`: runs several candidate servers interleaved batch by batch so they share the laptop's drift; checks every request's output against the baseline.
- `bench/exp_phase3.py`, `bench/profile_phase3.py`, `bench/matmul_paths.py`, `bench/report_phase3.py`: experiments, profiles, matmul micro-benchmark and table generation.

**Data flow.** Workload -> `static_server`: when free, take up to 32 waiting requests -> `generate_batch`: left-pad prompts, one padded prefill pass (fills the batch cache, gives each row's first token) -> decode loop: feed the B last tokens as one (B, 1) batch through the model (packed matmuls), argmax per row -> stamps per row -> virtual clock -> metrics -> lockstep summary -> RESULTS_LOG tables.

**Functions to read first:** `padded_causal_mask` (why padding queries must see themselves), `_generate_batch` (padding, the decode loop, the waste counters), `bench.lockstep.lockstep` (how to compare batch engines fairly on a noisy machine).

**Key concept 1: batching works because decode is memory-bound.** Making one token reads all ~500 MB of weights. Making 32 tokens in one pass still reads them once. It's like a bus: the trip costs about the same with 1 passenger or 32. Our decode step went from ~34 ms for 1 token to ~190 ms for 32 tokens (`phase3_stepmodel.json`), so per-token cost fell from 34 ms to ~6 ms.

**Key concept 2: the hidden penalty and the fix.** With 2 rows instead of 1, every matmul got ~2x slower (`phase3_profile_decode.json`). For 1 row, MKL uses a matrix-vector routine. For 2+ rows it uses the general routine, which first re-arranges (packs) the whole weight into a cache-friendly layout, on every call. Packing each weight once and reusing it removed most of that (+29-41% at batch 2-8). It's like re-sorting the whole pantry before every meal instead of keeping it sorted.

**Key concept 3: what static batching wastes.** The batch is fixed until its longest request finishes: about 25% of decode row-steps compute tokens nobody needs, 25-35% of the reserved KV slots are never used, and a request that arrives one millisecond after a batch starts waits for the whole batch. Orca's iteration-level scheduling (Phase 4) attacks exactly these.

**Interview questions (with model answers)**
1. *Why left padding for a decoder-only model?* So every row ends in the same column: the next token is always read from the last position, all rows share one cache write index, and new tokens are appended in lockstep. Padding keys are masked, and real tokens keep positions 0..p-1, so results equal the unpadded run.
2. *Why can a fully masked attention row break other rows?* Softmax over all minus-infinity gives NaN. In the value product a masked weight is 0, but 0 x NaN = NaN, so the NaN from a padding position spreads into later real rows. We let every query see itself, so padding rows stay finite junk that nothing reads.
3. *Batching raised throughput 3.4x. Why did p95 latency also fall?* Because the one-at-a-time server built a long queue: with all 48 requests waiting, the last one waited for 47 others. Batching serves them 32 at a time, so queueing time falls more than the per-request slow-down from sharing a batch.
4. *Why didn't batching help at 1 request per second?* Throughput can't exceed the arrival rate, and both servers kept up (mean batch 1.3). Only latency improved a bit.
5. *What is MKL weight packing and what does it cost?* MKL's general matmul first copies the weight into an internal blocked layout. Packing once ahead of time skips that per call. The cost is memory: +0.5-0.6 GB per packed row count here, and each copy is only valid for one row count.
6. *Why was ragged prefill slower even though it computes less?* Each prompt then runs as its own small matmul, which re-packs the weights 32 times and loses the batching of the weight reads. Computing the padding was cheaper than that.

**Practice exercise.** In `bench/exp_phase3.py`, run the `policy` experiment on a workload with a much wider spread of output lengths (`out_len=(4, 64)`). Does SJF or fcfs-similar beat FCFS now? Look at "wasted row-steps" and p99 latency, and explain the trade-off.
