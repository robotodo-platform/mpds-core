# Dataset executor removal — validation (11 November 2026)

## Change and rationale

Removed the Dataset-owned `SerialExecutor` implementation and all Dataset/track scheduling parameters and operation-entry hops. Dataset coordinates accepted operations, ordered writes, decoder context leases and close using existing locks, `Task`, and cancellation-safe `AsyncEvent` waiters. `AsyncEvent` now also supports inline waiter delivery after releasing its own mutex.

Native GStreamer retains direct `gst_pad_push()` for low-latency decoding and its native graph queues for encoding. Deferred codec completion and the encoder pump use one backend-owned `GstTaskPool` (GStreamer's default GLib `GThreadPool` implementation); no new MPDS worker, custom thread pool or generic async framework was added. Optional explicit codec factory schedules remain available. WebCodecs now defaults its own deferred tasks to the Emscripten browser event loop.

## Contract and breaking changes

- `CreateOptions::executor` and `OpenOptions::executor` are removed, as are the internal track-adapter executor arguments. Rebuild C++ consumers supplying these fields; no compatibility shim.
- Dataset coroutines run synchronously until an actual suspension point. Opening/parsing MP4 through GPAC, `FileIO`, and direct GStreamer submission may block the initiating thread. Completion may resume on a backend worker/event-loop thread; there is no caller-thread affinity guarantee.
- `Dataset::write()` completes after ordered input acceptance, not after final video encode/durable persistence. `close()` retains the flush/finalization barrier.
- The GPAC low-level I/O contract is synchronous. Genuine asynchronous MP4 payload reads/writes are a separate **enhancement**: [async MP4 I/O](../todos/async-mp4-io.md).

## Native validation

- Debug C++ test build completed.
- 19/19 native CTest cases passed, including real GStreamer H.264 codec, Dataset adversarial seeking, MP4 round-trips and JSON.
- Dataset concurrency and async event cancellation tests each passed 25 consecutive repetitions. The row-gate test was updated to hold a real first write during *schema validation* and cancel a queued second write; the fake invalid image is never submitted to GStreamer. The read/close tests block real `FileIO::read_at` calls.
- All six C++ Release benchmark targets compiled; Dataset benchmark smoke test passed.
- ASan/UBSan targeted CTest (Dataset concurrency, MP4 video tracks, coroutine/event): **3/3 passed**, followed by ten consecutive repetitions of each test.
- TSan targeted CTest: **3/3 passed** for ten consecutive repetitions of each test **with temporary dependency-side suppressions** for GStreamer/GLib/x264/FFmpeg. Without suppressions, instrumented x264/GStreamer report upstream-side races. The isolated coroutine/event test also passed unsuppressed TSan. This does **not** establish that the whole dependency stack is race-free or that all MPDS concurrency has been exercised.
- Fresh nanobind extension built against the current source: Python Image/video and JSON Object round-trips passed. A further test passed **24 independent Python reader open/seek/close sessions** on an eight-thread pool. This validates the native PoC, not the future complete mpds-python facade or installed wheel.
- C++ Emscripten fixtures compiled against current sources. Real Chromium and Firefox WebCodecs suites each passed **20/21 cases**, with **one explicitly unsupported HEVC case skipped** and **zero failures**. This includes Dataset mixed-track seeks, encoder/decoder error recovery, queued output/EOS stress and cancellation/destruction.
- Browser test fixture correction: a generic 64x64 H.264 round-trip must not request an exact `avc1.4d001f` profile/level because the browser may negotiate a different valid output. The test now checks actual reported `avcC` and decoded output; reconfiguration still validates the two epochs, ordering, and keyframe boundary. Production exact-request validation was not relaxed.
- GStreamer's default `GstTaskPool` uses a GLib thread pool with no fixed maximum worker count (`g_thread_pool_new(..., -1, ...)`); the backend remains non-serial. Existing codec locks and coroutine continuation gates passed the targeted validation, but a system-wide upper bound for concurrent backend work has not been established.
- The full-file `clang-format --dry-run --Werror` audit reports extensive existing nonformatted lines, including unchanged benchmark code; diff-based formatting and `git diff --check` should be used to avoid unrelated formatting churn.

## Release Dataset benchmark (x86-64, CPU)

GStreamer 1.28.8 H.264; GPAC `MemoryFile`; 64x64 RGB24 inputs; 96 frames per stream, GOP 12, B=0/B=2; 64 random queries. Candidate warmed before measurement. Medians: five previously saved baseline runs vs seven candidate runs, same Release build configuration. All timings are **microseconds per operation**; lower is better.

| Dataset operation | Before B=0 | After B=0 | Before B=2 | After B=2 |
|---|---:|---:|---:|---:|
| Write/encode | 107.4 | 102.1 | 78.9 | 83.9 |
| First read/decode | 25,442.6 | 24,070.7 | 832.6 | 768.4 |
| Steady sequential decode | 90.4 | 84.1 | 83.1 | 77.1 |
| Random seek | 431.1 | 403.5 | 491.2 | 465.5 |
| Batch random read | 114.5 | 112.1 | 108.4 | 105.5 |

Independent MP4 reference-fixture sequential read: 164.1 -> 158.9 µs; random read: 508.5 -> 494.0 µs. Read latency improved by roughly 3-7% in this narrow workload. Write results are mixed, with B=2 approximately 6% slower; treat differences as trial variation pending larger workload validation.

## Remaining

Validate CUDA/Jetson on device, the actual mpds-python distribution/facade, and any hardware-specific ownership/cancellation paths. Assess true async storage separately. Do not infer nonblocking I/O, bounded GStreamer worker growth, or per-codec serial callback execution from Dataset's now-scheduler-free contract. No compatibility shim was introduced and no commit was made.
