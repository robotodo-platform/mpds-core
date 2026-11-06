# M4 Dataset concurrency — ThreadSanitizer investigation (6 November 2026)

## Scope and isolated toolchain

Investigated Dataset and video-track concurrency with GCC 15.3
ThreadSanitizer (-fsanitize=thread -fno-omit-frame-pointer -O1 -g).
Dependency builds were isolated in /tmp/mpds-tsan-deps, leaving Pixi
packages and project build configurations unchanged:

| Component | Version | Instrumentation |
| --- | --- | --- |
| GLib/GObject/GIO | 2.90.0 | TSan |
| GStreamer core, queue and base plugins | 1.28.8 | TSan |
| GStreamer libav and x264 plugins | 1.28.8 | TSan |
| FFmpeg H.264 decoder and shared libraries | 9.0.2 | TSan, assembly disabled |
| x264 encoder and workers | revision baee400 / API 164 | TSan, assembly disabled |
| MPDS core, Dataset, track and executor tests | R3 working tree | TSan |

Restricted plugin search to these builds (plus the existing video-parser
plugin), setting GST_REGISTRY_FORK=no to avoid an unsanitized external
plugin scanner. Runtime dependencies were verified with ldd: GLib,
GStreamer, FFmpeg and x264 all resolve to the isolated instrumented
libraries, not the uninstrumented Pixi runtime. No upstream sources
were modified.

## MPDS finding and correction

Before correction, TSan produced 17 lock-order-inversion warnings in a
Dataset concurrency run. The GStreamer codec's flush() and
reconfigure() called start_pump() while holding the codec mutex.
Task::start() acquires the task execution gate, while the running
coroutine holds the gate and later acquires the codec mutex: opposing
lock-acquisition orders.

The codec now prepares the pump under the codec mutex, queues the command,
releases the mutex, then starts the task. The initial configure path
already started its pump outside the codec mutex. This introduces no
new worker pool, transport or public API. The MPDS lock-order warning
did not recur in subsequent TSan runs.

## Dependency reports and validation

**Without suppressions**, one representative Dataset concurrency run with
the fully instrumented stack produced 72 TSan reports: 58 in x264
encoder/worker code and 14 in GStreamer core (notably gst_object_unref
and sticky-event handling). None identified an MPDS-owned data race or
lock-order inversion after the fix. Counts and sites vary by run;
these reports are *not* proof that the dependency-side races are harmless.

Reports from prebuilt FFmpeg decoder workers disappeared after the
matching FFmpeg 9.0.2 libraries were instrumented, confirming that
incomplete instrumentation caused those earlier reports. Additional
video-track runs exposed GObject closure handling, GStreamer clock
calibration and GStreamer-libav decoder interactions; upstream-side
verification of these remains open.

To search for independent MPDS reports, a **temporary, diagnostic-only**
TSan suppression file outside the repository was used for the identified
dependency sites (GStreamer object, pad and clock access; GObject closures;
x264; GStreamer-libav). No suppression was added to MPDS production or
test configuration. Under this explicit limitation:

| TSan target | Consecutive runs without additional warnings |
| --- | ---: |
| mpds_dataset_concurrency_tests | 10/10 |
| mpds_video_track_tests | 10/10 |
| mpds_executor_tests | 10/10 |

The normal native CTest suite separately passed **21/21**, and selected
ASan/UBSan tests passed **3/3**, after the codec lock-order fix.

**Conclusion:** The MPDS lock-order finding is addressed, and no further
MPDS-owned race was detected in this test scope. The **unsuppressed
dependency stack is not TSan-clean**. No claim of universal thread safety
or upstream correctness is made. No upstream report was submitted and
no git commit was created. Dependency-side findings remain an independently
tracked upstream verification boundary.
