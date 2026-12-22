# Draft models (`--drafter`)

`--drafter --drafter-file FILE` is the third draft source for the speculative loop [`--mtp`](mtp.md)
and [`--ngram`](ngram.md) drive. The draft comes from a **draft model**: a small network trained for
one target model, shipped in a GGUF of its own, that reads the target's hidden states and proposes
the next tokens. A block-diffusion drafter (DFlash, and DSpark, which adds a small autoregressive
head to it) proposes a whole block in **one** forward pass, where a head drafts a token per pass.
Off by default.

The verify half is the one every source shares: the target decodes the confirmed token and the
drafts in one wider batch, the longest prefix that equals its own choice (its argmax, or a draw under
a sampling chain, [mtp.md](mtp.md#under-a-sampling-chain)) is kept, and the rest is rolled back. So
the same two statements hold as for the other sources, and
[mtp.md](mtp.md#it-is-exact-but-it-is-not-bit-reproducible) is where they are argued: nothing is
approximated (a draft is only ever accepted when it is what the model itself would have produced),
and the run is **not** bit-reproducible against an unspeculated one, because a batched verify is not
the same arithmetic as single-token decodes.

## Nothing here names a kind of drafter

The engine does not know what DFlash is. What a draft file is comes from its header, read by
llama.cpp's own speculative driver (`common_speculative_types_from_gguf`), and the same driver
moves the hidden states, runs the draft graph and keeps the draft state. The engine supplies the
loop around it and three things the driver's answer decides, all in one module
(`core/src/engine/draft_driver`):

- how the file is loaded (whole and resident, on the host or on the target's devices);
- the context it drafts in (an ordinary one over the draft model, reading the target through
  `ctx_other`; a head is the one kind that needs a context of the MTP type);
- the driver built over the two contexts.

A kind of drafter the driver learns with a submodule bump therefore needs no change in the engine,
no row in a table and no flag. Two consequences worth stating:

- **A file that turns out to hold an MTP head is driven as one.** `--drafter-file head.gguf` and
  `--mtp --mtp-head head.gguf` are then the same run. The converse is refused: `--mtp-head` takes a
  head and nothing else, because `--mtp` says the draft is the model's own head.
- **A file that is not a draft is refused at load**, by the parameter that named it, and so is a
  drafter whose vocabulary is not the model's: a drafter is trained for one model and converted with
  that model's tokenizer.

## Getting one

A drafter is trained for a specific model, and published as a checkpoint of its own next to it. Use
a GGUF conversion of it, or convert the checkpoint with llama.cpp's converter, which needs the
target's directory so the drafter inherits its tokenizer:

```bash
python third_party/llama.cpp/convert_hf_to_gguf.py <drafter checkpoint> \
    --target-model-dir <the model it was trained for> --outtype bf16 --outfile drafter.gguf
```

Then:

```bash
bmoe-cli -m model.gguf --drafter --drafter-file drafter.gguf --draft 8 -p "..."
```

With `--auto`, a `--drafter-file` typed without `--drafter` pairs the file with the model instead:
the plan times it beside the model's own head, one draft a load, each load also timing the decode
without a draft in windows of the same answers that skip it, and arms the fastest only where it
decodes faster than none by 10%. The server pairs the draft model of the model's folder
the same way, from the headers, for a plan and for a run told to use a draft model with no file named ([server-api.md](server-api.md)). The engine never looks for a file
itself ([hardware-planning.md](hardware-planning.md#a-model-held-in-memory-drafting-with-its-own-head)).

A full-vocabulary drafter carries no token embeddings and no output head: it uses the target's,
through the context it drafts for. That is why the file is small beside the model, and it is the
reason the draft context is created with the target context as its `ctx_other`.

## The settings it shares, and the one it does not

| Setting | With a drafter |
|---|---|
| `--draft N` | Tokens drafted per verify batch, `1` to `8`. The driver clamps it to the block the drafter was trained on. |
| `--mtp-p-min F` | Stops a draft at the first token the drafter gives less than this probability (a DSpark drafter with a confidence head uses that head). `0`, the default, always drafts the full width. |
| `--drafter-on-devices`, `--no-drafter-on-devices` | The draft model's weights on the devices instead of the host. With `--auto` the plan sets it. |
| `--draft-device NAME` | With the draft on the devices, the one device that computes it. Empty spreads it over the model's devices. With `--auto` the plan names the fastest where there are several. |
| `--temp`, penalties | Any, as for every source: under a sampling chain a draft is checked against a draw ([mtp.md](mtp.md#under-a-sampling-chain)). |

`--drafter-on-devices` is the same decision as `mtp-head-on-devices`, taken by the same planner
rule under its own name ([hardware-planning.md](hardware-planning.md#where-a-draft-file-is-computed)).
A draft runs every verify step, so it goes on the device that computes dense weights fastest,
whatever side serves. Beside a device expert cache it takes its bytes from the cache. Beside the
fitter's layers it takes the room the plan leaves free there, and short of that, room whole layers'
experts give by moving to the host. Either way the room is taken only where the draft's faster pass
is worth more than what the room would have served. It drafts on the host only where no device has
the room, and the plan says so. Measured why on a rented 32 GB card: with Qwen3.8-Flash-Next served
from the fitter's placement, a draft model the plan left on the host cost 10-15 ms against a 5.9 ms
target step, and drafting took the decode from 85.7 to 56.2 tok/s on code and from 98.7 to 41.9 on
prose. The rule knows the file's size and the device's rates, and nothing about what is in the file.

The draft width stops at `8` for every source. It is an evidence boundary, not a physical one
(`SpecConfig::draft_max_limit`): a block drafter is trained on wider blocks than that, and raising
the bound for it is a measurement this engine has not made yet (see [What is measured](#what-is-measured)).

## Why it can lose here

For the same reason every source can, and it is the reason this is a setting and not a default.
The verify positions route **independently**, so a layer's read set widens from `k` experts toward
`N × k` wherever routing differs across adjacent tokens. Where the experts are resident and the
compute is on a device, a wide verify costs little more than a narrow one and a block of accepted
tokens is nearly free. Where the experts are streamed, the widened read set is flash reads, and a
rejected draft pays for them and buys nothing. A drafter's own cost is the opposite of a head's on
that axis: it routes no experts of the model (it is a small dense network unless its header says
otherwise), so drafting itself reads nothing from the model file.

Acceptance is a property of the drafter and of the text. A drafter trained on answers without
reasoning text drafts reasoning text badly; one trained for another revision of the model is a
different model's drafter.

## How it is wired

- **Load** (`Session::open`): the draft kind is read from the header; the file is loaded as a model
  of its own with `detail::draft_file_model_params`.
- **Contexts**: the target gets `n_rs_seq = --draft`, as for every source, so a rejected tail is a
  restore and not a replay. The draft context comes from `detail::draft_context_params`: its own
  narrow graph and KV, no rollback snapshots, no device expert cache, no eval callback (its weights
  are not the streamer's), and the per-sequence output cap the driver's own sizing rule gives a
  sequence drafting `--draft` tokens, since a block drafter emits its whole draft in one decode and
  has it sampled on the backend.
- **Prefill** goes through the driver, as with the head: the drafter's KV is filled from the
  target's hidden states for every prompt chunk, or the first draft is conditioned on a state that
  never saw the prompt.
- **Per step**: draft, rewind the draft context to where the draft started, verify on the target,
  let the draft context catch up on the accepted prefix from the target's own hidden states, roll
  the target back over the rejected tail. The loop is the one in
  [mtp.md](mtp.md#how-it-is-wired); only the producer changed.
- **Checkpoints and the device cache**: the draft context's state is saved beside the target's
  (`context_checkpoints`), and when the device expert cache makes the contexts again the driver is
  made again over the new pair.

### Draft memory accounting

The planner's draft allowance is a capacity estimate, not a runtime allocator report. In
`draft_device_bytes` the known weight bytes are kept distinct from the context allowance:

- **KV** is derived from the target's projected device context divided across its layers and
  multiplied by the draft's block count (one for an MTP head, the drafter's block count for a
  separate drafter). This is a proxy, not a measurement of the draft context's actual KV layout.
- **Compute** is estimated at the draft's narrow ubatch width from the target's per-token compute
  slope, with a vocabulary-sized output-buffer floor. It is not the backend's observed buffer size.
- **Target input buffers** are estimated separately in the planner formula: a drafter that reads
  target layers needs F32 layer-input rows; an MTP head needs F32 hidden-state rows. These are
  device-side costs even when the draft weights themselves stay on the host.
- **Measured context allowances** (`head_context_mb` / `drafter_context_mb`) replace the
  derived KV-plus-compute allowance when applicable; they do not identify the KV and compute
  portions individually. A front-end's `draft_context_bytes` is an all-in override and likewise
  does not expose component sizes.

The placement rule uses the combined allowance when deciding whether a device has room, but the
separately displayed `draft model` ledger row currently represents known draft weights only.
The capacity fitter's context and compute rows remain authoritative for allocations already
included in its projection. The planner does not currently receive allocator-level, per-device
measurements for the draft context, so splitting that allowance into visible KV and compute rows
would turn proxies into apparently exact figures. After the speculative driver has wired both contexts (and any shared input tensors), the session
loader reads the pinned llama.cpp context interface and reports per-buffer-type sizes attributed to the owning backend device. The categories below deliberately separate persistent sequence state from scheduler workspace and target-owned input:

- **KV/state** comes directly from the Draft context's sequence-memory object (memory->memory_breakdown()),
  not the combined llama_context::memory_breakdown().context field. It is a buffer-capacity
  accounting value, not token occupancy; architectures with recurrent state may include that state
  alongside KV. Draft contexts currently set `moe_cache_size = 0`, so they do not allocate their own
  expert cache. The direct sequence-memory accessor also avoids accidentally folding a future cache
  into KV/state: llama.cpp's combined context column merges such cache bytes without identifying
  them separately.
- **Scheduler compute** is the current reserved graph-workspace capacity for each backend of the
  Draft context. In the pinned llama.cpp revision, `llama_context::memory_breakdown()` reads
  `ggml_backend_sched_get_buffer_size()` for each backend and adds those sizes into a map keyed by
  buffer type. Thus backends that use the same buffer type are intentionally coalesced into that
  buffer type's owning device row; distinct buffer types remain separate. The target and Draft
  do not share this scheduler: each `llama_context` creates and owns its own `ggml_backend_sched_t`
  through `sched_new()`, and the pinned `llama_context::memory_breakdown()` reports that context's
  scheduler buffers unconditionally. `ctx_other` is used to expose the target's memory module to a
  draft-model context; it does not attach the target scheduler to the Draft context. The pinned
  `llama-context.cpp` and `ggml-backend.cpp` contain no `sched_child` path. Therefore reading
  `draft->memory_breakdown().compute` measures the Draft context's own scheduler, without omitting
  a child scheduler or adding the target's scheduler a second time. This conclusion is tied to the
  pinned llama.cpp revision and must be revisited if its context/scheduler ownership changes.
  This is a capacity snapshot, not bytes allocated by the latest Draft step, cumulative allocation traffic, or a
  measure of currently live tensors. It can include graph intermediates and backend scratch/workspace.
  The scheduler is reused when its parameters permit, specifically to avoid reallocating its compute
  buffers; a graph with a different shape does not by itself mean the buffer grew. A later reserve or
  graph allocation can resize/reallocate a buffer when the existing capacity is insufficient, and
  the next measurement reports the then-current size. The session samples this breakdown after each Draft graph and each target-state catch-up graph,
  outside the graph's timed work. **Current** is the latest reported scheduler capacity for each
  owning device. **Peak** is the maximum *sum across that device's buffer types in one observed
  snapshot* since the Draft context was created; it is not the sum of each type's independent peak,
  which could combine sizes that never coexisted. **Capacity changes** counts transitions in the
  reported size of each backend buffer type (growth, shrink, disappearance, and a buffer type first
  appearing after the baseline, treated as a transition from zero). Repeated graphs that reuse the
  same capacity do not increment this counter. The initial context snapshot establishes the baseline
  and is not counted as a resize.

  Separately, the diagnostic reads llama.cpp's lifetime graph-reallocation counters from
  `llama_perf_context()`: graph reallocations with **unchanged** or **changed scheduler graph-size
  capacity**. This classification is the scheduler's `graph_size_changed` flag, not a comparison
  of buffer byte capacities or the graph's current node count. These counters come from the
  scheduler's reallocation callback; llama.cpp deliberately excludes reallocations
  caused only by backend-assignment changes. They are actual scheduler graph-reallocation events,
  not inferred from capacity deltas. The counters are lifetime totals and are not reset by
  `llama_perf_context_reset()`. The engine's tracker is reset only when a newly accepted Draft
  context is installed, so its capacity peak/change history and these lifetime counters share the
  same context boundary; failed context candidates are never sampled. In the pinned upstream llama.cpp revision
  [135fff3b](https://github.com/Helldez/llama.cpp/blob/135fff3b15d93a69d8a029bcc22cf2455f58918e/src/llama-context.cpp)
  and [ggml-backend.cpp](https://github.com/Helldez/llama.cpp/blob/135fff3b15d93a69d8a029bcc22cf2455f58918e/ggml/src/ggml-backend.cpp),
  the context callback increments these counters only after a scheduler reallocation and ignores
  backend-assignment-only changes. Thus a same-size graph reallocation can be reported even when
  capacity is unchanged, while a changed capacity without a callback remains visible only as a
  capacity change.

  The public breakdown does not expose buffer object identity, so capacity observations alone cannot
  prove that a same-size replacement occurred or distinguish allocator reuse from a free-and-reallocate
  at an unchanged size. llama.cpp's `memory_breakdown()` already branches on `model.no_alloc()`:
  ordinary contexts report `ggml_backend_sched_get_buffer_size()` (allocator-backed capacity), while
  `no_alloc()` contexts report `backend_buf_exp_size` (expected graph capacity, not a backing
  allocation). The probe now labels this distinction as `scheduler_compute_source` in the session
  measurement and `/api/info`/state payload: `allocated_buffers`, `expected_no_alloc`, or
  `unavailable`. The payload also exposes scheduler peak, capacity-change counts, per-device
  availability, and both lifetime reallocation counters, so a client need not mistake an expected
  capacity for measured allocator usage.
- **Input** is the target-owned row buffer consumed by Draft: DFlash/DSpark enables target
  layer-input extraction, while an MTP head enables target hidden-state extraction and sets the
  Draft context's state source to the target. A dedicated backend tensor contributes its full
  backing allocation and device. When llama.cpp falls back to host rows, the probe sums only the
  target context's corresponding `embd_layer_inp` or `embd_nextn` view sizes from its
  `buf_output` arena and attributes those exact slices to that arena's owning backend device.
  Draft-context output rows are excluded because they are not the target input consumed by Draft.
  If a host buffer type has no owning device in ggml's registry, it is attributed to `CPU`, not to
  an accelerator or an ambiguous `unknown` bucket; logits, ordinary embeddings, and sampler
  scratch are excluded.

These are backend buffer-accounting sizes for sequence memory and scheduler workspace, plus exact
reserved input-slice sizes for host-backed rows; they are not before/after free-VRAM estimates.
For ordinary allocating contexts, the memory and scheduler values reflect their backend buffers.
With llama.cpp's model.no_alloc() path they are simulated/expected capacities, as noted above.
Neither output arena is charged in full to input. The existing
`head_context_mb` / `drafter_context_mb` free-memory delta remains a coarse aggregate for the
planner's historical allowance and is not used to derive the component rows.

Device grouping uses the owning `ggml_backend_dev_t` handle exposed by each buffer type, not
the human-readable device name. This matters because ggml's device properties describe `name` as a
label and explicitly allow `device_id` to be NULL; neither field is a guaranteed process-wide key.
The telemetry therefore keeps distinct registered device handles separate even when their names
match. Display labels include the backend registry name and the process-wide ggml device index (and
`device_id` when present). Every buffer type for which `ggml_backend_buft_is_host()` is true is
reported under `CPU`, including pinned/host buffer types associated with a device handle; those
bytes are host memory, not device VRAM. Unknown non-host buffer types remain in an `unknown`
bucket. These labels are diagnostic identities for the current process, not persistent hardware IDs.

The current end-to-end fixture is explicitly CPU-only, so it checks host attribution and
component/availability invariants, not separation across multiple accelerators. The handle-based
key removes name-based coalescing in the implementation, but a multi-accelerator runtime claim still
requires a fixture that actually opens Draft buffers on more than one backend; the current test does
not make that claim.

The probe deliberately uses llama.cpp's internal C++ context interface in `llama-context.h`
(`memory_breakdown()`, input-tensor getters, and host output-buffer views) at the repository's pinned submodule revision;
it must be reviewed whenever that gitlink changes. The measurements are exposed in `draft_memory`
on `GET /api/info` and state events, and shown in the Android and web status cards. Per-device
availability flags distinguish measured components from unavailable ones; missing measurements
are never filled from planner estimates. The engine log carries the same availability distinction.
These runtime measurements are not folded into the planner's target projection or memory ledger,
and the log does not claim that a Draft allocation is already included in the target's projected rows.

As with the head, speculation is off for a conversation holding an image: the draft reads tokens,
and an image's are embeddings.

## Reading the numbers

The CLI's summary lines are the ones [mtp.md](mtp.md#reading-the-numbers) explains, prefixed
`drafter:`; the counters keep their historical `mtp_` names in the summary and the CSV whatever the
source (`mtp_drafted`, `mtp_accepted`, `mtp_decodes`, `drafted_steps`), and the CSV header says
`spec=drafter`. The split of streamed bytes into "the head's own routing" and "the widened verify
batch" is printed for the head only: a drafter reads no expert of the model.

## What is measured

`tests/drafter_session_test.cpp` (the `drafter_session` test) runs a real session over the tiny
MoE fixture, streamed, with a tiny block-diffusion drafter generated for it
(`scripts/make-tiny-moe.py --arch dflash`). Its weights are random, so nearly every draft is
rejected, which is the path a mistake corrupts silently: a second model loaded, hidden states moved,
a block drafted, a wide verify, the tail rolled back, and the same again on a second turn. It also
proves the two refusals above. It proves the machinery, not a speed.

Off by default, and the speed depends on where the experts run. On a 16 GB laptop (`--auto`, 256
tokens, temperature 0, tok/s on a code prompt / a prose prompt), with the experts computed on the
device from its expert cache as draft PRs
[#741](https://github.com/Helldez/BigMoeOnEdge/pull/741) and
[#749](https://github.com/Helldez/BigMoeOnEdge/pull/749) run them:

| Model | No draft | Own head, draft 3 | Drafter, draft 3 | Drafter, draft 8 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 24.2 / 20.1 | 34.6 / 30.2 | 37.7 / 30.4 (DFlash, Q8_0) | 26.7 / 25.5 |
| Qwen3.8-Flash-Next Q2_0 (62 GB) | 12.9 / 13.3 | no head | 14.8 / 15.3 (DFlash2) | 10.5 / 8.1 |

- **Acceptance** is 54-71% of the drafted tokens at draft 3. A longer draft is accepted less and
  widens the verify more, so draft 8 loses on both models.
- **The cache pays for the verify width.** On Flash-Next, whose experts do not all fit, the expert
  cache hit rate falls from 90.6% without a draft to 84.9% at draft 3 and 71.4% at draft 8: the
  read set widening that [Why it can lose here](#why-it-can-lose-here) describes.
- **Greedy text is not the no-draft text.** At temperature 0 the answers depart after a few dozen
  tokens, as the batched verify makes them do with every source
  ([mtp.md](mtp.md#it-is-exact-but-it-is-not-bit-reproducible)).
- **On main's streamed path it measured no gain**: 17.0 tok/s with the drafter against 21.4 without
  on code (2026-11-15), the verify width paid in flash reads.
- **The n-gram source** (`--ngram`) did not pay on the same runs.

How to repeat any of these is the [benchmark method](benchmark-method.md): the same model with and
without the drafter, on the same machine.

### A genuine multi-device test backend

The pinned ggml revision can support a deterministic multi-device telemetry fixture without
pretending that two CPU labels are two accelerators. Its backend ABI has a registry object
(`ggml_backend_reg`) that enumerates device objects, and each device owns its own buffer type.
The internal implementation header `ggml-backend-impl.h` defines those objects and their
interfaces; `ggml_backend_register()` registers a complete registry and adds its enumerated
device handles to the process registry. `ggml_backend_buft_get_device()` then returns the exact
owning handle carried by each buffer type.

The fixture also exercises the production source-to-component adapter: sequence-memory buffer
sizes are mapped only to KV/state, and scheduler-compute buffer sizes only to compute, with both
categories preserved independently for each backend buffer type.

The implemented fixture is a small, test-only synthetic backend registry with **two
separately allocated device objects**. Both return the same display name (`TEST-ACCEL`), while
their buffer-type objects point to different device handles. The fixture creates real ggml backend
buffer objects with those buffer types and distinct byte sizes. It does not execute tensor graphs:
this test is about buffer ownership and telemetry accounting, not accelerator kernel correctness.
The two-device registry is registered once in the standalone test process; ggml has no public
unregister operation, so the dedicated executable gives the fixture a clean registry lifetime.

The production buffer-observation aggregation and device-labeling logic now lives in
`core/src/engine/draft_memory_telemetry.cpp`. The live context probe and the fixture both use
that exact implementation. The test feeds it actual ggml buffer types from the two registered
devices, and asserts all of the following:

- the two same-named device handles produce two telemetry rows, not one;
- their backend registry identity and process-local device indices make the labels distinct;
- KV/state, compute, and input byte counts stay attached to the buffer type's owning device;
- a host buffer type without an owning device remains in the CPU bucket;
- zero-sized observations do not create availability claims.

This gives a **real ggml multi-device registration and allocation-ownership test**, but it does
not claim that a Draft session scheduled graph work across both synthetic devices. A synthetic
backend with no graph executor cannot establish scheduler placement, kernel execution, or
multi-accelerator Draft runtime behavior. Keep the existing tiny-model session test as the
end-to-end CPU path, and add a separate opt-in hardware integration run only when a machine with
two supported accelerator devices is available. Do not count the synthetic fixture as proof of
multi-GPU execution.

The relevant pinned interfaces were inspected at llama.cpp gitlink
`135fff3b15d93a69d8a029bcc22cf2455f58918e`: `ggml_backend_register`,
`ggml_backend_reg_i::get_device_count/get_device`, `ggml_backend_device_i`,
`ggml_backend_buffer_type`, `ggml_backend_buffer_init`, and
`ggml_backend_buft_get_device`. Because the device and registry object layouts live in the
internal implementation header, the fixture must be reviewed whenever the llama.cpp gitlink
changes. This is deliberately a test-only backend and must not be linked into production targets.


### Draft model weights by device

Draft memory telemetry reports the Draft model's own backend allocations separately from its sequence KV/state, scheduler compute buffers, and target-owned input rows. The `model_bytes` field is sourced from the Draft `llama_model::memory_breakdown()` and grouped by the owning backend buffer type/device; host-backed allocations remain attributed to CPU. A non-zero value confirms a model-weight allocation attributed to that buffer type, but does not by itself prove every tensor layer was placed there. The opt-in two-GPU session test sums all reported model-weight rows to form the denominator, then prints each selected GPU's share of all model allocations and its share of the combined selected-GPU allocations. CPU/host (including pinned-host) and any other device rows are reported separately. It requires a non-zero model allocation on each selected GPU, but deliberately does not impose a fixed percentage or a 50/50 split: valid layer sizes and backend buffer packing can produce uneven placement. The telemetry also publishes `model_source_bytes` (the sum before device grouping), `model_total_bytes` (the sum after grouping), `model_unclassified_bytes` (non-host model allocations with no backend device owner), and `model_bytes_consistent`. The model-backed hardware test requires source and grouped totals to match and rejects any unclassified model bytes, so an unknown buffer owner cannot silently inflate the placement denominator. These shares describe allocator-backed buffer accounting, not tensor-layer counts or proof that every layer is resident on the GPU.
