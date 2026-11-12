# Async contract and execution ownership audit — 2026-11-11

Scope: current working tree, including the existing local track-adapter edits.
Production code was not changed. This is a source audit plus isolated native
task/executor probes, not a throughput comparison or a browser validation run.

## Decision

Keep coroutines for Dataset operations that actually wait. Use backend callbacks
to implement completion notification. Keep nonblocking `try_receive()` for
draining already available output. Do not use periodic polling to drive progress.

Coroutines, callbacks, and polling describe different parts of this problem:
coroutines compose operations; callbacks deliver backend events; polling checks
state. None requires Dataset to own a worker thread.

Remove the mandatory Dataset executor from the codec contract. Backend factories
should choose their own control context, with backend-specific injection where
needed. Separately specify where Dataset continuations execute and how blocking
storage/codec calls are offloaded. A shared application runtime is appropriate;
one thread per Dataset is unnecessary.

For a deliberate runtime consolidation, prefer evaluating Asio's completion-token
model first: one asynchronous operation can support callbacks and `co_await`,
without maintaining two independent implementations. Keep this behind an MPDS
boundary until native and Emscripten integration is proven. A library substitution
alone will not fix execution ownership, unbounded queues, or lifecycle semantics.

## Findings

### 1. Execution policy crosses the abstraction boundary — high priority

`src/dataset.cpp:154–171` creates a native SerialExecutor by default, rejects
inline dispatch, and requires an external dispatcher on WASM. `create`, `open`,
`write`, `read_scheduled`, iterator `next`, `read_batch_impl`, and `close` post to
it. The same Schedule is captured by decoder factories and passed through track
adapters to codec factories (`dataset.cpp:51–122`, `332–341`, `551–574`).

This couples storage serialization, backend control, and user continuation
execution. It adds work even to synchronous JSON access and cache hits. An
external serial dispatcher also lets unrelated Datasets delay one another.

Nuance: Dataset does not own all backend processing threads. Native encoding
already inserts a GStreamer `queue` with a four-buffer limit
(`src/codecs/av_gstreamer/codec.cpp:793–802`), and WebCodecs owns its codec work.
Dataset dictates the MPDS control/completion dispatcher around those systems.

### 2. Some apparently async work blocks that shared dispatcher — high priority

Native normal decoding directly invokes `pipeline_->submit()` under the codec
mutex (`av_gstreamer/codec.cpp:1431–1459`); submission uses `gst_pad_push()`
at line 1051. There is no GStreamer queue inserted by MPDS for decoding.
Consequently synchronous decoding and downstream work can occupy the Dataset
worker. Encoding also pushes into a bounded GStreamer queue and can block when
it fills. FileIO itself is synchronous (`include/mpds/utils/io.hpp`). Returning a
Task does not make these calls nonblocking.

Removing Dataset's worker without replacing its offload responsibility would
move this blocking onto the caller, possibly a UI/event-loop thread. Use a shared
blocking-work executor where necessary. Backend callbacks should publish state
and notifications; do not execute arbitrary Dataset/user work while holding
backend locks or inside GStreamer streaming callbacks.

### 3. Track progress depends on backend dispatch mechanics — high priority

`src/container/mp4_track_decoder.cpp:319–325` checks `decode_queue_size()` and
yields to its executor so queued submissions can run. This is a scheduling
protocol embedded in a container adapter. It is neither codec completion nor
backpressure. Normal direct native decoding returns zero; browser decoding
reports MPDS jobs waiting for dispatch (`av_webcodecs/codec.cpp:761–813`), rather
than the browser's actual decode queue.

Replace this dependency with explicit admission/backpressure and readiness
notification. Keep packet pumping separate from receiving output: reordered
video can require several inputs before any frame appears. Simply awaiting one
frame after every submitted packet can stall. Preserve seek thresholds, reference
decoding, output caching, and the existing end-of-input flush behavior.

### 4. Admission and memory bounds are missing — high priority

Native `Codec::send()` appends to `commands_` and increments `queued_inputs_`
without a capacity limit (`av_gstreamer/codec.cpp:1452–1455`). Browser encoding
also appends to `commands` (`av_webcodecs/codec.cpp:1104–1107`). Dataset writes
complete after submission and draining currently available output, not after
encoding/persistence (`mp4_track_encoder.cpp:127–158`). A producer can accumulate
frames faster than codecs consume them. The downstream four-buffer GStreamer
queue does not bound the preceding MPDS command queue or output queues.

Define completion precisely: accepted input, encoded output, and finalized file
are distinct milestones. Add bounded admission, an awaitable capacity operation,
or a nonblocking `try_submit` result plus capacity notification. Bound buffered
output too, and ensure flush drains output while waiting so bounded queues do not
deadlock. Retain an explicit close/finalize durability boundary.

### 5. The custom Task runtime carries avoidable cost and subtle obligations

Every promise includes a mutex, condition variable, and separately allocated shared
recursive execution gate (`include/mpds/utils/task.hpp:42–49`). A child initially
allocates its own gate even though awaiting it can replace that gate with its
parent's (`171–175`). Schedule/event suspension adds shared continuation state
and type-erased functions. `AsyncEvent::signal()` posts every waiter
(`src/utils/async_event.hpp:69–79`). Dataset's shared state event wakes all write
ticket waiters when only one can acquire the write lease.

`MP4TrackEncoder::configure()` and `write()` are coroutines with no suspension
points (`mp4_track_encoder.cpp:97–108`, `127–159`). Make these ordinary synchronous
helpers. Use an async mutex/targeted FIFO handoff for write admission and a
separate drain notification for close, rather than broadcast-and-recheck.

Move blocking waiting to a boundary `sync_wait` adapter rather than putting a
condition variable in every task. Treat task lifetime and cancellation as a
separate design: the present gate prevents queued callbacks from resuming a
destroyed frame. Removing it without equivalent ownership/join guarantees is
unsafe. Dropping an awaiting Task also does not undo frames already submitted
to the backend.

The Task type should not be treated as a general concurrent future. Its
`await_suspend` installs a continuation and replaces the gate without a
completion-registration handshake; `started_` is not atomic. Concurrently
starting/awaiting a running Task needs either an explicit unsupported-use rule
or a correctly synchronized operation state. This is a source-level concern;
no race reproducer or claim of a race in current Dataset use is made here.

### 6. Completion context and blocking wait need explicit contracts

Task final suspension transfers directly to the awaiting coroutine
(`task.hpp:65–74`), so user code may continue on the Dataset/backend dispatcher.
That behavior needs documentation or an explicit caller completion executor.
An execution context is different from the context a backend uses internally.

A probe confirmed deadlock when a callback on SerialExecutor invokes
`hopped(executor.schedule()).get()`: the callback blocks waiting for the same
worker to run its queued continuation. A two-second timeout terminated it with
exit status 124. Native Python bindings currently release the GIL and block on
`.get()` (`bindings/python/module.cpp:390–439`); they are synchronous wrappers.
Keep blocking waits at external synchronous boundaries and disallow them on a
required progress thread. Browser APIs need promise/event-loop integration.

## Recommended contracts and ownership

| Layer | Contract | Execution responsibility |
| --- | --- | --- |
| Dataset read/batch/iterator/close | Awaitable, may complete immediately | Compose work and protect Dataset invariants; no dedicated thread |
| Dataset write | Awaitable bounded admission with documented completion milestone | Preserve row ordering and timestamp validation across suspension |
| Track helpers that cannot suspend | Ordinary synchronous functions | No coroutine or mandatory scheduling |
| Codec submission | Synchronous acceptance with explicit capacity, or awaitable admission | Backend handles its own control ordering |
| Codec output | `try_receive()` plus awaitable readiness; optionally a combined receive | Callback-driven, race-free notification; ready values can return inline |
| Codec flush | Awaitable barrier for all preceding output, including errors | Backend owns EOS/reconfigure/reset ordering |
| Storage | Synchronous core with explicit offload adapter as needed | Shared blocking executor; container locking retained |
| User completion | Explicit documented context, with optional executor adaptation | Independent of backend control context |

Do not replace the output interface with a one-input/one-output coroutine.
Configuration-only output, frame reordering, and flush transitions require a
streaming contract. A combined receive must distinguish output, terminal state,
reset/cancellation, and errors; it must coordinate with feeding and flush.

On GStreamer, retain the optimized direct decode path when explicitly executing
on a suitable worker. Keep ordered control/drain logic private to that backend;
not every command queue is redundant. On WebCodecs, make calls directly on its
owning browser event loop when already there. Marshal only at an actual context
boundary. Preserve generation guards and the asynchronous `VideoFrame.copyTo`
barrier already present in `webcodecs.mjs:224–239`.

An inline-ready completion is useful, but changing Schedule to invoke inline
today is unsafe: code signals under codec locks and currently relies on deferred
continuations. Publish completion after releasing locks and adopt a tested
registration protocol before relaxing that requirement.

## Library evaluation

| Option | Useful delegation | Assessment for this repository |
| --- | --- | --- |
| Asio / Boost.Asio | Completion tokens, coroutine composition, executors/strands, cancellation plumbing | First choice for consolidating a runtime; share context/workers and use resource-specific serialization. Adapt GStreamer and browser callbacks; an event loop still needs a host. |
| libcoro | Task, sync_wait, events, mutexes, queues | Smaller coroutine-oriented candidate if retaining a narrow MPDS runtime. Its event resumes waiters on the signaling thread; it is not a drop-in AsyncEvent replacement. Prove cancellation and WASM support. |
| cppcoro | Task/event/sync_wait design and implementations | Useful reference/candidate; task completion also determines continuation thread. Validate actual toolchain support and lifecycle semantics before adoption. |
| stdexec | Sender/receiver composition, coroutine/scope integration | Worth a separate prototype if standard execution interoperability is a goal. A larger contract/toolchain change than this cleanup needs. |

Recommendation: fix ownership and define cancellation/backpressure first, then
prototype one native codec and one browser operation with Asio. Adopt only if it
deletes Task/AsyncEvent/executor machinery rather than adding a parallel runtime.
Do not introduce an Asio worker per Dataset, a new thread per codec, or a native
I/O scheduler into the browser. Library events cannot automatically preserve the
current cancel-by-frame-destruction behavior.

Primary references checked for this audit:

- [Asio completion tokens](https://www.boost.org/doc/libs/latest/doc/html/boost_asio/overview/model/completion_tokens.html) and [immediate completion](https://www.boost.org/latest/doc/html/boost_asio/overview/composition/immediate_completion.html).
- [libcoro task and event documentation](https://github.com/jbaldwin/libcoro/blob/main/README.md).
- [cppcoro task and scheduling documentation](https://github.com/lewissbaker/cppcoro/blob/master/README.md).
- [stdexec documentation](https://nvidia.github.io/stdexec/).
- [GStreamer appsink callbacks](https://gstreamer.freedesktop.org/documentation/app/appsink.html) and [WebCodecs specification](https://www.w3.org/TR/webcodecs/).

## Measured scheduling cost and validation limits

An isolated `/tmp/mpds-async-audit.cpp` probe used the current Task header and
`src/utils/executor.cpp`, compiled with `c++ -std=c++20 -O2 -pthread -Iinclude`.
For 20,000 iterations on this host:

| Probe | Observed cost |
| --- | --- |
| Await immediately completing child Task inside a coroutine loop | 73–75 ns/operation across three trials |
| Await child Task that always schedules, same loop | 191–196 ns/operation across three trials |
| Create immediate Task and `.get()` on every iteration | 102 ns/operation, one trial |
| Schedule Task and `.get()` on every iteration | 4,169 ns/operation, one trial |
| `sizeof(Task<void>::promise_type)` | 128 bytes, excluding frame captures and separate gate allocation |

The coroutine-loop queued path mostly runs on the worker after its first hop;
the blocking-per-call path includes worker/caller wakeups. These are exploratory
microbenchmarks, not statistically controlled Dataset measurements. They show
removable overhead, not a promised video throughput improvement. Codec work,
copies, disk I/O, and seek pattern may dominate actual workloads.

Before implementation acceptance: compare JSON and cached reads, sequential and
random video reads, many independent Datasets, saturated producer memory usage,
and browser event-loop responsiveness. Preserve the existing concurrency,
cancellation, close, reconfigure, seek, B-frame, and error-propagation tests.
Add targeted checks for readiness-registration races, same-executor blocking
wait rejection, bounded admission, and callback completion context. Native
sanitizers and real browser tests are required for a runtime migration. No full
test suite, sanitizer suite, or library/backend migration was run for this audit.

## Migration order

1. Define operation completion, caller context, cancellation, object lifetime,
   and queue capacity. Dataset/iterator owners must outlive outstanding work,
   or operations must own shared state and close must join it.
2. Remove non-suspending track coroutine helpers; replace write broadcast
   wakeups with targeted handoff while preserving close/drain behavior.
3. Prototype the replacement completion runtime on native and browser builds.
4. Give backend factories private execution policy; separate storage offload and
   caller completion from it. Remove the decoder's queue-size/yield protocol.
5. Remove Dataset-owned threads and mandatory operation-entry hops once resource
   ordering and callback lifetimes no longer depend on them. Keep required
   asynchronous boundaries explicit. Measure end-to-end results before removing
   further queues or specialized native decode optimizations.
