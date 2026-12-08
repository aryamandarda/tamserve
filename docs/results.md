# tamserve: results

Every measurement behind the README, with the command that produces it. All on
one machine: an RTX 4090 (24 GB), an AMD EPYC 9354 limited to 8.8 cores, PyTorch
2.15 with CUDA 13.2, Python 3.11, bf16 autocast (how these models normally run
on a GPU), EdgeTAM at commit `7711e01`. How the engine works is in
[how-it-works.md](how-it-works.md).

"Stock" is the tracker in Meta's EdgeTAM repository, used as it comes: Meta's SAM 2
video predictor as it stood in late 2024, which also runs the SAM 2.1 models.
Meta's separate SAM 2 repository has since changed its predictor (it can add
objects mid-video and has its own compiled mode); SAM 2.1 is measured against
that newer code too, in [its own section](#against-metas-current-sam-2-code).
"Compiled" stock is its
modules compiled the way Meta's `vos_optimized` mode compiles SAM 2 (EdgeTAM's
repository ships no compiled mode), in `torch.compile`'s `max-autotune` mode,
with the one compiler fix the engine also uses (see
[Compiling](how-it-works.md#compiling)); without that fix compiled stock ran at
126 frames/s instead of 186. The models' optional step that fills pinhole gaps in
masks needs a CUDA extension built at install time; it is not built here, so
neither stock nor tamserve applies it.

## Throughput

`bench/throughput.py`. Synthetic 640x360 frames already on the GPU (cost depends
on tensor shapes, not on what the pixels show), one object per camera, every
object's memory full. Frames per second are summed over cameras.

### Against stock's strongest setup

Stock runs one compiled process per camera, sharing the GPU through NVIDIA MPS,
which lets the processes' work overlap on the GPU. The engine is one compiled
process (`Engine(compile=True)`). Both are measured by the same code: a worker
process runs for a 20-second window after a 10-second lead-in, synchronises with
the GPU after every frame (stock) or step (engine), and counts the frames it
finishes and the time they took. Stock's frames with a memory that is still
filling, at the start of each pass over its video, are left out because they
are cheaper.

```bash
python bench/throughput.py --arms procs-compiled --procs 1,2,4,8                    # stock
python bench/throughput.py --arms engine-procs --procs 1 --sizes 1,2,4,8,16,32,64   # tamserve
```

| cameras | stock, frames/s | tamserve, frames/s | | stock GPU / host memory | tamserve GPU / host memory |
|---|---|---|---|---|---|
| 1 | 177 | 219 | 1.24x | 1.1 / 2.6 GB | 1.1 / 3.2 GB |
| 2 | 258 | 286 | 1.11x | 2.2 / 5.2 GB | 1.3 / 3.2 GB |
| 4 | 294 | 333 | 1.13x | 4.3 / 10.5 GB | 1.6 / 3.2 GB |
| 8 | 280 | 323 | 1.15x | 8.6 / 21.1 GB | 2.2 / 3.2 GB |
| 16 | | 322 | | | 2.9 / 3.2 GB |
| 32 | | 319 | | | 3.3 / 3.2 GB |
| 64 | | 321 | | | 5.7 / 3.2 GB |

GPU memory is what `nvidia-smi` reports in the middle of the window. Each stock
process holds its 64-frame video on the GPU (0.75 GB), which is subtracted here.
Stock was not run past 8 processes: 16 did not start on this host, whose
container limits threads, and would need 17 GB of GPU memory before any video.
Two earlier runs of each side landed within 4% of these: stock at 177 to 178,
259 to 260, 297 to 300 and 282 to 289, the engine at 217, 283, 331 and 322.

The engine copies every mask to the CPU in these numbers and stock leaves its
masks on the GPU. With `--gpu-masks` the engine does the same and gains about
1% (220, 287, 332, 325, 320, 323 and 326 frames/s, measured on the build just
before the last code review, when the engine's column read 217, 283, 331, 322,
320, 319 and 326).

### One process, median step

The same engine measured inside one process, as the median of 30 steps, with
peak GPU memory actually allocated. The uncompiled engine and stock on one
camera are measured the same way. This table, the two after it, start-up and
memory were measured on the build just before the last code review; the
like-for-like and accuracy tables were measured again after it.

```bash
python bench/throughput.py --arms stock-eager,stock-compiled,engine-eager,engine-compiled --sizes 1,2,4,8,16,32,64
python bench/throughput.py --arms engine-compiled --engine-mode default --sizes 1,2,4,8,16,32,64
```

| cameras | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| stock, uncompiled | 57 | | | | | | |
| stock, compiled | 186 | | | | | | |
| tamserve, uncompiled | 55 | 109 | 212 | 207 | 195 | 193 | 186 |
| tamserve, `compile="default"` | 115 | 233 | 323 | 315 | 315 | 317 | 316 |
| tamserve, `compile=True` | 217 | 291 | 350 | 339 | 337 | 332 | 328 |
| peak GPU memory, `compile=True` | 0.3 GB | 0.4 GB | 0.6 GB | 1.1 GB | 1.5 GB | 2.4 GB | 4.6 GB |

A quarter of the memory at 64 cameras is the benchmark's own frames (8 per
camera). When steps are queued without waiting for each one's masks
(`gpu_masks=True`, `bench/engine_profile.py --gpu-masks`), the engine reaches
255, 320, 354, 343 and 343 frames/s at 1 to 16 cameras.

### What each change bought

The compiled engine at 1, 2, 4, 8 and 64 cameras, frames/s, in the order the
changes were made. None of them changes a mask: uncompiled, one camera is still
bit-identical to stock after all of them.

| engine | 1 | 2 | 4 | 8 | 64 |
|---|---|---|---|---|---|
| batched and compiled, as it stood | 104 | 158 | 239 | 284 | 269 |
| no waiting inside a step | 114 | 227 | 305 | 302 | 275 |
| tuned kernels; CUDA graphs for calls of 1 or 2 rows; encoder in pieces of 4 | 221 | 275 | 322 | 326 | 309 |
| one position encoding, not one per frame; 16 objects per pass | 220 | 288 | 347 | 340 | 334 |

One and two cameras depend on how busy the host's CPU is: the second row
measured 98 and 188 on another run.

### Where a step goes

`python bench/engine_profile.py --stages`. Milliseconds per camera per step,
each stage timed with the GPU synchronised around it, so the stages add up to
more than the step where they overlap.

| cameras | frames/s | step, per camera | image encoder | memory attention | mask decoder | memory encoder | GPU idle |
|---|---|---|---|---|---|---|---|
| 1 | 220 | 4.55 | 2.57 | 1.65 | 1.16 | 0.71 | 14% |
| 2 | 288 | 3.48 | 1.82 | 1.19 | 0.65 | 0.44 | 11% |
| 4 | 347 | 2.88 | 1.40 | 1.00 | 0.57 | 0.38 | 6% |
| 8 | 340 | 2.94 | 1.48 | 0.96 | 0.33 | 0.27 | 3% |
| 16 | 338 | 2.96 | 1.45 | 0.98 | 0.28 | 0.26 | 4% |
| 32 | 337 | 2.97 | 1.42 | 0.98 | 0.28 | 0.27 | 2% |
| 64 | 334 | 2.99 | 1.41 | 0.98 | 0.27 | 0.27 | 3% |

## Start-up

Time until the engine is ready, from `ready_s` in `bench/throughput.py`. "First
time" is with PyTorch's on-disk caches empty
(`TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` pointed at an empty folder).

| | first time on a machine | later |
|---|---|---|
| `Engine(compile=True)` | 1,190 s | about 95 s |
| `Engine(compile="default")` | 164 s | 45 to 75 s |
| uncompiled | 2 s | 2 s |
| stock, compiled, one process | 325 s | 16 to 28 s |

The engine compiles five batch sizes, each for every memory length an object
passes through, so that nothing compiles later; stock compiles one.

## Accuracy

### The bar: stock against itself

`bench/noise_floor.py`, DAVIS 2017 validation, 30 videos, 61 objects. How much
stock's own masks change when nothing about the model changes:

| stock against stock | mean overlap (IoU) | worst 1% of frames | lost objects |
|---|---|---|---|
| the same run twice | 1.000 | 1.000 | 0 |
| an object tracked alone, then next to the video's other objects | 0.990 | 0.40 | 0 |
| bf16, then fp32 | 0.983 | 0.24 | 0 |

Against the hand-drawn masks the two middle runs score 0.7988 and 0.7991: stock
moves by 0.0002 from batch size alone, and single objects by up to 0.02. That is
rounding, and it is the size of change batching is allowed to make.

### The engine against stock

`bench/accuracy.py` (`--compile best` for the compiled engine). The 30 DAVIS
videos are cameras that join 3 frames apart and leave when their video ends, so
every step mixes objects that are starting, filling their memory, and in steady
state: 10.7 cameras at once on average, 26 at most. Stock tracks each video on
its own. Accuracy is mean overlap with the hand-drawn masks, averaged over
videos. "Lost" counts frames where stock had an object and the engine did not;
"extra" the reverse.

| model | stock | tamserve | change | videos better / worse | lost / extra | overlap with stock's masks |
|---|---|---|---|---|---|---|
| EdgeTAM | 0.8686 | 0.8684 | -0.0002 | 14 / 16 | 0 / 2 | 0.988 |
| EdgeTAM, `compile=True` | 0.8686 | 0.8685 | -0.0002 | 14 / 16 | 0 / 0 | 0.987 |
| SAM 2.1 tiny | 0.8807 | 0.8807 | +0.00005 | 16 / 14 | 0 / 0 | 0.997 |
| SAM 2.1 tiny, `compile=True` | 0.8807 | 0.8806 | -0.00003 | 14 / 16 | 0 / 0 | 0.995 |
| SAM 2.1 small | 0.8850 | 0.8846 | -0.0004 | 15 / 15 | 0 / 0 | 0.996 |
| SAM 2.1 base+ | 0.8893 | 0.8893 | +0.0001 | 12 / 18 | 0 / 0 | 0.998 |
| SAM 2.1 large | 0.8919 | 0.8918 | -0.0001 | 18 / 12 | 0 / 1 | 0.996 |

The extra frames are all in one video (kite-surf), where stock drops a small
object for a frame or two and the engine keeps it. Compiled results are not
repeatable to the last digit from one build to the next: an earlier build of
the compiled EdgeTAM engine scored 0.8689 (+0.0002, 17 videos better, 13 worse),
and of SAM 2.1 tiny 0.8805. The largest single-video
changes are in the videos where stock varies most against itself: -0.019
(EdgeTAM, paragliding-launch) and -0.009 (SAM 2.1 small, pigs), which is most
of that model's -0.0004.

### Bit for bit

`pytest` (`tests/test_engine.py`): with `Engine(exact=True)` one camera gives
masks identical to stock's on every frame, on the CPU and the GPU, for EdgeTAM
and SAM 2.1 tiny, for mask, box and click prompts. 35 tests pass on a machine
with two GPUs; 27 run without one.

### Raw frames

Everything above feeds the engine frames resized on the CPU by `prepare()`,
exactly as stock resizes them. A frame handed to `step()` as decoded is resized
by the engine on the GPU instead, and a pixel can then differ from stock's by 1
(`bench/accuracy.py --frames raw`):

| model | stock | tamserve, frames from `prepare()` | tamserve, raw frames | lost |
|---|---|---|---|---|
| EdgeTAM | 0.8686 | 0.8684 | 0.8685 | 0 |
| EdgeTAM, `compile=True` | 0.8686 | 0.8685 | 0.8682 | 0 |
| SAM 2.1 tiny | 0.8807 | 0.8807 | 0.8808 | 0 |

## Memory

### Against video length

`python bench/memory.py`. One object; peak GPU memory allocated while tracking.

| frames | stock | stock, video and outputs kept in host memory | tamserve |
|---|---|---|---|
| 200 | 2.7 GB | 0.35 GB on the GPU, 2.4 GB on the host | 0.28 GB |
| 400 | 5.1 GB | 0.35 GB on the GPU, 4.8 GB on the host | 0.28 GB |
| 800 | 9.8 GB | 0.35 GB on the GPU, 9.5 GB on the host | 0.28 GB |

Stock grows by about 12 MB per frame wherever it keeps it. The engine's memory
does not depend on how long a camera has been running.

### Against cameras

In the throughput tables above: 2.2 GB of GPU memory and 3.2 GB of host memory
for 8 cameras in one process, against 8.6 GB and 21.2 GB for eight stock
processes.

## SAM 2.1

SAM 2.1 keeps 4,096 memory tokens per frame where EdgeTAM keeps 512, so memory
attention is most of a step (6 of 11 ms per camera for SAM 2.1 tiny) and the GPU
is the limit from one camera on. Batching cameras cannot raise its frame rate;
the engine's lead over stock is what removing the waits and the per-frame
position encodings is worth.

SAM 2.1 tiny, measured exactly as EdgeTAM above (`--model sam2.1-tiny`).
Compiled, one process per camera for stock, one process for the engine:

| cameras | stock, frames/s | tamserve, frames/s | | stock GPU / host memory | tamserve GPU / host memory |
|---|---|---|---|---|---|
| 1 | 77 | 83 | 1.08x | 1.4 / 2.2 GB | 1.6 / 3.7 GB |
| 4 | 85 | 87 | 1.01x | 5.4 / 8.9 GB | 2.4 / 3.7 GB |
| 8 | 83 | 87 | 1.05x | 10.7 / 17.8 GB | 3.4 / 3.7 GB |
| 16 | | 85 | | | 6.0 / 3.7 GB |
| 32 | | 86 | | | 6.6 / 3.7 GB |

One process, median step:

| cameras | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| stock, uncompiled | 58 | | | | | |
| stock, compiled | 80 | | | | | |
| tamserve, uncompiled | 74 | 76 | 77 | 74 | 72 | 71 |
| tamserve, `compile=True` | 89 | 92 | 92 | 89 | 89 | 88 |

At 8 cameras a step costs 10.8 ms per camera: memory attention 5.9, image
encoder 4.3, mask decoder 0.5, memory encoder 0.2. The compiled engine took 918
seconds to be ready the first time and about 75 after that. The larger SAM 2.1
models were measured for accuracy only.

### Against Meta's current SAM 2 code

The tracker in EdgeTAM's repository is a late-2024 copy of Meta's. Meta's own
SAM 2 repository has moved on since: its tracker follows each object
independently, can add an object after tracking has started, and has a compiled
mode (`vos_optimized`). So SAM 2.1 was measured again against that code, the
`sam2` package at version 1.1.0, installed next to tamserve with
`uv pip install sam2` and selected in the benchmarks with `--stock`.

Everything in this section comes from one session on a second machine: an RTX
4090 with an AMD EPYC 9684X, PyTorch 2.15 with CUDA 13.2. SAM 2.1 tiny, one
object per camera, counted as in [Throughput](#throughput).

Meta's compiled mode does not run on PyTorch 2.15. It stops with "accessing
tensor output of CUDAGraphs that has been overwritten by a subsequent run". It
was therefore measured two ways: as it comes, in an environment with PyTorch
2.5.1 (the oldest its repository supports), and on PyTorch 2.15 with its
modules compiled by the recipe used for the other stock.

One process per camera sharing the GPU through NVIDIA MPS for the three stock
columns, one process for tamserve, all compiled:

| cameras | Meta's code, its own compiled mode (PyTorch 2.5.1) | Meta's code, compiled as the other stock is | EdgeTAM repository's tracker | tamserve |
|---|---|---|---|---|
| 1 | 91 | 88 | 78 | 88 |
| 2 | 93 | 90 | 91 | 89 |
| 4 | 92 | 89 | 90 | 92 |
| 8 | 89 | 86 | 87 | 91 |
| 16 | | | | 91 |
| 32 | | | | 91 |

Frames per second, summed over cameras. One camera in one process, median
frame: Meta's code 75 uncompiled, 94 in its own compiled mode and 91 compiled
as the other stock is; the EdgeTAM repository's tracker 56 and 78; tamserve
uncompiled 71, 73, 75 and 73 at 1, 2, 4 and 8 cameras.

| cameras | Meta's code, GPU / host memory | tamserve, GPU / host memory |
|---|---|---|
| 1 | 1.3 / 1.5 GB | 1.8 / 4.3 GB |
| 2 | 2.5 / 3.0 GB | 1.6 / 4.3 GB |
| 4 | 5.0 / 6.0 GB | 2.4 / 4.3 GB |
| 8 | 10.0 / 12.0 GB | 3.4 / 4.3 GB |
| 16 | | 6.0 / 4.3 GB |
| 32 | | 6.6 / 4.3 GB |

Meta's figures are for its own compiled mode and leave out the 0.75 GB of video
each process holds on the GPU. On PyTorch 2.15 the same processes took 21.0 GB
of host memory at 8 cameras.

Against video length (`bench/memory.py --model sam2.1-tiny --stock sam2`): Meta's
code holds 2.7 GB of GPU memory after 200 frames and 10.2 GB after 800, or 0.27
GB on the GPU and 9.8 GB on the host when told to keep its video and outputs
there. tamserve holds 0.32 GB.

Accuracy on DAVIS 2017, as in [The engine against stock](#the-engine-against-stock)
but with Meta's current code as the reference (`bench/accuracy.py --stock sam2`):

| model | Meta's code | tamserve | lost / extra |
|---|---|---|---|
| SAM 2.1 tiny | 0.8809 | 0.8807 | 0 / 0 |
| SAM 2.1 tiny, `compile=True` | 0.8809 | 0.8806 | 0 / 0 |
| SAM 2.1 small | 0.8850 | 0.8846 | 0 / 0 |
| SAM 2.1 base+ | 0.8894 | 0.8893 | 0 / 0 |
| SAM 2.1 large | 0.8919 | 0.8918 | 0 / 1 |

For SAM 2.1, then, speed is level with Meta's current code, because the GPU is
the limit for both. What tamserve changes is memory, which stays put as cameras
are added and as time passes, and the interface: frames arrive one at a time
from live cameras instead of from a video loaded in full.

## A live loop

`bench/live.py`. The throughput tables start from frames that are already
resized and on the GPU. This starts from video: a 30 frames/s H.264 file read
with OpenCV stands in for each camera, one object per camera, EdgeTAM compiled.
Measured on a second machine, an RTX 4090 with an AMD EPYC 9684X.

What one frame costs before the engine sees it:

| | 720p | 1080p |
|---|---|---|
| decoding | 1.5 ms | 2.9 ms |
| resizing on the CPU with `prepare()`, as stock does | 16.0 ms | 23.5 ms |
| the engine's own upload and resize, 8 frames together | 0.44 ms | 0.73 ms |

The engine copies a round's raw frames into one buffer of page-locked memory,
uploads them in one go and resizes them on the GPU, following PIL step for step
so that pixels match `prepare()`'s or differ by 1.

Frames per second from video to masks, summed over cameras, 720p:

| cameras | `prepare()` in the loop | raw frames | raw frames, a decoding thread per camera | the engine alone |
|---|---|---|---|---|
| 1 | 43 | 150 | 192 | 191 |
| 4 | 48 | 210 | 288 | 337 |
| 8 | 51 | 215 | 273 | 330 |
| 16 | 50 | 206 | 268 | 324 |

and 1080p:

| cameras | `prepare()` in the loop | raw frames | raw frames, a decoding thread per camera | the engine alone |
|---|---|---|---|---|
| 1 | 31 | 136 | 175 | 191 |
| 4 | 34 | 161 | 253 | 339 |
| 8 | 35 | 138 | 238 | 328 |
| 16 | 35 | 146 | 236 | 321 |

In the first two columns every frame is decoded in the loop, one after another.
In the third each camera has a thread that decodes its next frame while the
current round is tracked, which is what the README's example does. "The engine
alone" tracks frames that were prepared beforehand.

Frames that are already resized but still in host memory cost the engine 12 to
14% when it uploads them (355 down to about 305 frames/s at 8 cameras on the
two-GPU machine below). Uploading each one before the step, or through a
page-locked buffer, won back a few percent at most.

## Two GPUs

### One process each

Two RTX 4090s in one machine with an AMD Ryzen 9 7950X. EdgeTAM compiled, one
object per camera, frames already on the GPU, frames per second in total:

| cameras per GPU | one GPU | two GPUs, one process each |
|---|---|---|
| 4 | 371 | 739 |
| 8 | 355 | 707 |
| 16 | 355 | 708 |

`CUDA_VISIBLE_DEVICES=0 python bench/throughput.py --arms engine-procs --procs 1 --sizes 4,8,16`,
and the same with `=1` at the same time. Each process then sees its GPU as the
first one and reuses the code the other compiled, so the second starts in 42
seconds. A GPU addressed as `cuda:1` inside one process compiles everything
again (813 seconds).

### Through a Router

`bench/router.py`. Every camera plays a 30 frames/s H.264 file in a loop at its
own frame rate, as a live camera sends frames, with one object each, and the
router places the cameras. Given more cameras than the GPUs can keep up with,
every camera skips frames and the total is what the GPUs can do. Delay is from a
frame being decoded to its masks reaching the router. Two RTX 4090s in one
machine with an AMD EPYC 7742 (a shared host, slower than the others here: one
engine reached 253 frames/s on it, against 337 on the EPYC 9684X).

| video | GPUs | cameras | frames/s | each camera | delay, median / 95th percentile |
|---|---|---|---|---|---|
| 720p | 1 | 16 | 241 | 15 | 84 / 98 ms |
| 720p | 2 | 32 | 476 | 15 | 82 / 109 ms |
| 720p | 2 | 12 | 359 | 30, all of them | 20 / 31 ms |
| 1080p | 1 | 16 | 199 | 12 | 97 / 121 ms |
| 1080p | 2 | 32 | 343 | 11 | 109 / 149 ms |

The router put the same number of cameras on each GPU every time, and every
camera got the same share. Two GPUs give 1.98 times one at 720p and 1.72 times
at 1080p, where decoding 32 cameras of 1080p video, every frame of which has to
be decoded even when it is skipped, starts to compete for the processor. The
router was ready in 132 to 150 seconds with both GPUs, the second worker
starting from the code the first compiled.

Each camera's decoder gets one thread. Left to itself, OpenCV's FFmpeg decoder
starts one per core for every camera; on this host 32 cameras at 1080p then
held both GPUs to 55 frames/s, against 343 with one thread each, and the other
rows rose by 4 to 11%. (The first and third rows were measured before that
change; at 16 cameras of 720p it made no difference.)

### Across machines

Two machines, each with one RTX 4090: A, with an AMD EPYC 9684X in California,
and B, with an AMD EPYC 7C13 in Utah. Each ran `tamserve worker --compile`
listening on its own machine only; the router ran on A and reached B's worker
through an SSH tunnel. The cameras were real RTSP streams: MediaMTX on each
machine served the 720p and 1080p clips in a loop at 30 frames/s, and each worker
opened them on its own machine, as cameras on each site would be. One object per
camera; delay is from a frame being decoded to its masks reaching the router on
A, with B's clock matched to A's when it connected.

| video | workers | cameras | frames/s | each camera | delay, median |
|---|---|---|---|---|---|
| 720p | A | 16 | 267 | 16.7 | 78 ms |
| 720p | B, from A | 16 | 236 | 14.7 | 105 ms |
| 720p | A and B | 32 | 494 | 15.4 | 79 ms on A, 107 ms on B |
| 720p | A and B | 12 | 358 | 30, all of them | 18.5 ms on A, 39.6 ms on B |
| 1080p | A | 16 | 229 | 14.3 | 87 ms |
| 1080p | A and B | 32 | 400 | 12.5 | 89 ms on A, 123 ms on B |

Together the two machines did 98% of what they did separately at 720p (494
against 267 + 236). B's results took about 21 ms longer to arrive, the trip from
Utah to California through the tunnel; the rest of B's extra delay at full load
is its slower rounds. At 1080p two machines beat two GPUs in one machine (400
against 343), because each decodes only its own cameras. The router was ready in
a tenth of a second: a remote worker compiles once, when it starts.

`bench/router.py --workers 127.0.0.1:7300,127.0.0.1:7301 --token-file token --source rtsp://127.0.0.1:8554/cam{i}`
on A. 38 tests passed on A.

## People

`PeopleTracker` against SAM 3's own video tracker, both finding and following
"person". How it works is in [how-it-works.md](how-it-works.md#following-people).

This section comes from a different machine from the rest of the page: an RTX 4090
(24 GB) with an AMD EPYC 7742, of which the machine may use 30 cores, PyTorch 2.15
with CUDA 13.2. CPU threads are capped with `OMP_NUM_THREADS=16`, because the
machine reports 255 cores and PyTorch otherwise starts a thread for each and
stalls. SAM 3 is Meta's code at commit `f1647e8` with its defaults, and its video
tracker keeps frames and tracking state in host memory, without which it runs out
of GPU memory sooner. Both systems run on this one machine, on the same frames.
The engine is compiled (`compile=True`) and so are the looks, unless a row says
otherwise.

`pip install "tamserve[sam3]"` installs SAM 3 from PyPI (0.1.4) instead of that
commit. From a clean install with it, the default setting on the crowded streets
scores 72.3 where the table below has 72.6.

HOTA is the usual score for tracking, from 0 to 100: the geometric mean of how
well people are found (DetA) and how well each keeps one id over time (AssA),
averaged over how strictly a mask has to overlap its label. IDF1 is the share of
people-frames given the right id. Scored with TrackEval at commit `12c8791`. Time
is wall time per camera-frame once the GPU has finished; reading frames from disk
is not counted.

```bash
uv pip install "sam3 @ git+https://github.com/facebookresearch/sam3@f1647e8d0c1d280991f4d1b7d974c2704537fe66" \
    "setuptools<81" einops psutil pycocotools scipy tabulate remotezip
scripts/setup_trackeval.sh
```

### Homes

The 116 videos of BURST's validation set that come from Charades and have every
person labelled: people filming themselves at home, mostly one or two to a video,
34,039 frames at 10 frames a second, labelled once a second
(`bench/people_homes.py` fetches them and lays them out). `PeopleTracker` runs all
116 at once, as 116 cameras; SAM 3 takes one video at a time.

| system | HOTA | DetA | AssA | IDF1 | ID switches | ms per frame | GPU memory, peak |
|---|---|---|---|---|---|---|---|
| SAM 3's own tracker | 87.8 | 80.1 | 96.3 | 90.1 | 2 | 126 | 9.6 GB |
| `PeopleTracker` | **89.6** | 85.7 | 93.8 | 94.0 | 6 | **8.9** | 9.2 GB |

```bash
uv run python bench/people_homes.py
uv run python bench/people.py --data data/homes --compile
uv run python bench/people.py --data data/homes --system sam3
```

Of the 8.9 ms, 4.5 are the looks (2,376 of them at 64.7 ms each) and 4.4 are
following. Not compiled, on every fourth video, it scores 91.7 at 16.3 ms a frame,
with a look at 94.7 ms.

### Crowded streets

MOTS20's four training sequences: pedestrians in city streets, about 9 labelled
people a frame, every frame labelled. SAM 3's tracker cannot finish a whole
sequence in 24 GB, so both systems are scored on each sequence's first 100
frames, 400 frames in all.

| system | HOTA | DetA | AssA | IDF1 | ID switches | ms per frame | GPU memory, peak |
|---|---|---|---|---|---|---|---|
| SAM 3's own tracker | 77.7 | 70.2 | 88.6 | 91.2 | 1 | 521 | 18.5 GB |
| `PeopleTracker`, a look every frame | **78.3** | 74.0 | 85.1 | 89.9 | 32 | 183 | 4.4 GB |
| a look every frame, `hold=15` | 78.6 | 74.1 | 85.7 | 90.1 | 17 | 180 | 4.4 GB |
| every 2nd frame, `hold=15` | 76.2 | 71.5 | 83.7 | 87.6 | 14 | 115 | 4.4 GB |
| every 5th frame, `hold=15` | 74.0 | 68.2 | 82.9 | 86.1 | 15 | 65 | 4.4 GB |
| every 15th frame, the default | 72.6 | 64.0 | 84.8 | 85.1 | 4 | **44** | 4.4 GB |

```bash
mkdir -p data/mots && curl -fL -o data/mots/MOTS.zip https://motchallenge.net/data/MOTS.zip && unzip -q data/mots/MOTS.zip -d data/mots
uv run python bench/people.py --max-frames 100 --compile --look-every 1      # add --hold 15, and so on
uv run python bench/people.py --max-frames 100 --system sam3
```

With a look on every frame `PeopleTracker` finds people better than SAM 3's
tracker and swaps ids more often. Looking less often trades accuracy for time.
In a crowd a look costs 82 to 85 ms, more than in a home, because there are more
outlines to draw.

### The threshold

SAM 3 gives each outline a confidence. An outline needs 0.7 to start a new person,
and the finder's own threshold, 0.4, to confirm someone already followed. That
second number is a trade between the two kinds of scene:

| finder threshold | homes, HOTA | crowds, a look every 15th frame | crowds, a look every frame (`hold=15`) |
|---|---|---|---|
| 0.4, the default | 89.6 | 72.6 | 78.6 |
| 0.5 | 89.7 | 72.3 | 78.0 |
| 0.6 | 90.0 | 72.1 | 77.3 |
| 0.7 | 90.4 | 71.9 | 76.3 |

`PeopleTracker(engine, finder=PeopleFinder(threshold=0.7, compile="default"))` is
the setting for rooms with few people.

```bash
uv run python bench/people.py --data data/homes --compile --threshold 0.7
```

### Cameras per GPU

Cameras replay the videos in a loop; frames are read ahead on CPU threads, as live
frames would already be decoded.

| home cameras | frames/s per camera | frames/s in total | step, median / 95th percentile |
|---|---|---|---|
| 8 | 7.7 | 62 | 130 / 141 ms |
| 16 | 5.3 | 85 | 189 / 257 ms |
| 32 | 2.8 | 88 | 362 / 431 ms |
| 64 | 1.4 | 91 | 706 / 782 ms |

| crowded cameras | people followed | frames/s per camera | frames/s in total |
|---|---|---|---|
| 2 | 28 | 13.5 | 27 |
| 4 | 52 | 6.6 | 26 |
| 8 | 105 | 2.7 | 22 |

```bash
uv run python bench/people_load.py --data data/homes --compile --cameras 8,16,32,64
uv run python bench/people_load.py --data data/mots/MOTS --compile --cameras 2,4,8
```

### Memory over time

| | SAM 3's own tracker | `PeopleTracker` |
|---|---|---|
| one home video repeated to 3,000 frames, GPU memory | out of memory (24 GB) at frame 423 | 3.5 GB at frame 500 and at frame 3,000 |
| 16 home cameras for 12 minutes | not possible: one video at a time | 3.7 GB at minute 1 and at minute 12; step 188 to 190 ms throughout |

Host memory in the 12-minute run went from 5.9 to 6.1 GB.

```bash
uv run python bench/people.py --data data/homes --long 3000 --compile
uv run python bench/people.py --data data/homes --long 3000 --system sam3
uv run python bench/people_load.py --data data/homes --compile --cameras 16 --minutes 12
```

### Packed crowds

MOT20's four training videos, each one's first 200 frames, run as four cameras:
squares and station halls with 91.5 labelled people a frame on average. MOT20
labels people with boxes around the whole person, hidden parts included, so here
each mask is scored as the box around it. "Covered" is the share of labelled
people that some followed person's box overlaps by at least a half. These two
rows come from the second machine of [Anything you name](#anything-you-name).

| setting | people followed per frame | covered, everyone | covered, those at least three quarters visible | ID switches | ms per frame |
|---|---|---|---|---|---|
| the default | 53.9 | 46% | 72% | 118 | 122 |
| `start=0.5` | 70.8 | 58% | 84% | 214 | 169 |

```bash
curl -fL -o data/MOT20.zip https://motchallenge.net/data/MOT20.zip && unzip -q data/MOT20.zip 'MOT20/train/*' -d data
uv run python bench/people_crowd.py --compile              # add --start 0.5
```

With 90 people in a frame SAM 3 is less sure of each one, and the confidence
needed to start following someone, 0.7, leaves out a quarter of those in plain
view. `PeopleTracker(engine, start=0.5)` follows more of them and swaps ids
nearly twice as often. Looking more often does not help here: a look every 5th
frame covered 75% of the clearly visible people and a look every frame 74%. The
box score (HOTA 42.7 and 46.0) is a floor, since a mask covers only the part of a
person that can be seen and the label's box covers all of them.

## Anything you name

`Tracker` against SAM 3's own video tracker, both finding and following what a
phrase names. How it works is in
[how-it-works.md](how-it-works.md#following-what-you-name).

Two more machines, each an RTX 4090 (24 GB) with PyTorch 2.15 and CUDA 13.2: one
with an Intel Core i9-13900K for the phrases, the cameras per GPU and the memory
run, one with an AMD Ryzen 7 5700X for the cameras that do not move. On each,
SAM 3 and `Tracker` run on the same frames, one after the other with nothing else
on the GPU, and no time is compared across machines. SAM 3 is set up as in
[People](#people). SAM 2.1 large follows between looks unless a row says
otherwise, a look comes every 3rd frame, the engine is compiled (`compile=True`)
and so are the looks.

Time is wall time per frame and prompt, once the GPU has finished. A camera asked
for two things counts as two, because SAM 3's tracker takes one prompt a session
and would run twice.

`pip install "tamserve[sam3]"` installs SAM 3 from PyPI (0.1.4), not the commit
SAM 3 is measured at here. From a clean install with it, every 8th pair of the
benchmark below, not compiled, scores 50.1 at 45.3 ms a frame, where this setup
scores 49.7 at 44.9 on the same pairs.

### Phrases on a moving camera

SA-Co/VEval is Meta's own video benchmark for SAM 3. Its smart-glasses videos are
20 seconds long at 6 frames a second, filmed from the wearer's head, each paired
with phrases such as "the white scarf" or "the spiral staircase", and every
matching object is outlined on every frame. 224 pairs from 117 videos are used
here, 108 of them pairs where the phrase names nothing in the video and a tracker
should stay silent. `Tracker`'s settings were chosen on 40 other videos of the
set, which are left out (`bench/named_saco.py` lists them). `Tracker` runs all
224 pairs at once, as 224 cameras; SAM 3 takes one at a time.

| system | HOTA | found (DetRe) | right (DetPr) | AssA | IDF1 | ID switches | ms per frame | GPU memory, peak |
|---|---|---|---|---|---|---|---|---|
| SAM 3's own tracker | **59.4** | 61.1 | 63.3 | 76.9 | 64.2 | 154 | 100.5 | 14.2 GB |
| `Tracker` | 56.3 | 56.5 | 66.1 | 71.6 | 61.0 | 173 | **40.7** | 12.7 GB |
| `Tracker`, EdgeTAM follows | 54.6 | 54.5 | 63.8 | 70.6 | 59.6 | 232 | 25.7 | 9.3 GB |
| EdgeTAM, a look every 5th frame | 54.1 | 52.5 | 67.2 | 69.1 | 59.4 | 172 | 16.9 | 9.2 GB |

"Found" is the share of what is there that is outlined, "right" the share of what
is outlined that is there. The scores are TrackEval's HOTA over the pairs, as on
the rest of this page, not Meta's own cgF1.

```bash
uv run python bench/named_saco.py                       # needs access to facebook/SACo-VEval on Hugging Face
uv run python bench/named.py --compile                  # add --model edgetam, --look-every 5
uv run python bench/named.py --system sam3
```

`Tracker` reaches 95% of the score of SAM 3's tracker in two fifths of the time,
and 92% in a quarter of it with EdgeTAM following. It is right slightly more often
than SAM 3's tracker and finds less: a look judges one frame alone, where SAM 3's
tracker scores every frame with what it already follows as context. Of the 40.7
ms, 21.1 are the looks (9,141 of them at 62.4 ms each) and 19.6 are following.

How much faster depends on the processor as well as the GPU. SAM 3's tracker
spends more of its time on the CPU than `Tracker` does: on another RTX 4090
machine with a slower processor it took 130 ms a frame on these videos, where an
earlier version of `Tracker` took 42.6.

**Answers at once.** SAM 3's tracker gives each frame's answer 15 frames late, and
an object it drops in that time never shows. `Tracker` answers at once, so a false
find shows until it is removed. Scored as if it too answered 15 frames late
(`--late 15`), `Tracker` gets 56.5: waiting would buy 0.2 of a point.

**Looking more often does not help.** A look every 2nd frame scored 0.7 higher
than a look every 3rd for 1.3 times the cost, and a look on every frame 0.5 higher
for twice the cost. More looks find more, and nearly as much of the extra is wrong.

### SAM 3.1

In March 2026 Meta released SAM 3.1. Its tracker follows the objects of a video in
shared passes, up to 16 to a bucket, where SAM 3's follows each by itself, and
Meta's notes report it about 7 times faster with 128 objects on an H100, with
mixed accuracy on text-prompted video.

Here are the two on every 4th pair of the benchmark above (56 pairs, 36 of which
name nothing in view), beside `Tracker`, on a fourth machine: an A100 (40 GB) with
an Intel Xeon Gold 6138. Meta's two run as their builders give them: not
compiled, frames and tracking state on the GPU, and SAM 3.1 without FlashAttention
3, which needs an H100. `Tracker` ran all 224 pairs at once, as above, which is
where its time and memory come from, and is scored here on the same 56. On all
224 it scored 56.3, and 54.6 with EdgeTAM, as in the table above.

| system | HOTA | found (DetRe) | right (DetPr) | AssA | ID switches | ms per frame | GPU memory, peak |
|---|---|---|---|---|---|---|---|
| SAM 3's own tracker | **53.9** | 52.0 | 61.8 | 72.1 | 35 | 119.4 | 13.2 GB |
| SAM 3.1's own tracker | 43.1 | 36.1 | 72.6 | 58.0 | 38 | 102.4 | 23.0 GB |
| SAM 3.1 under SAM 3's rules | 43.6 | 39.6 | 69.5 | 56.0 | 99 | 102.7 | 23.0 GB |
| `Tracker` | 49.7 | 45.5 | 62.7 | 68.1 | 32 | **40.2** | 12.7 GB for the 224 |
| `Tracker`, EdgeTAM follows | 46.7 | 43.7 | 59.6 | 63.6 | 39 | 27.1 | 9.3 GB for the 224 |

On these videos SAM 3.1 takes a seventh less time than SAM 3 and 1.7 times the
memory, and scores 10.8 points lower: it finds 36% of what is there where SAM 3
finds 52%. Its builder sets three rules stricter than SAM 3's (an object shows
only after three detections in a row, detections at the picture's edge are
dropped, and an object no look matches is hidden at any age). Giving it SAM 3's
three, the third row, changes little, so they are not the reason.

A phrase here names one or a few things, and that seems to be where SAM 3.1 is
weak. An [open report](https://github.com/facebookresearch/sam3/issues/661) on
Meta's repository measures the same: one object followed alone is tracked much
worse than the same object followed among others. With many objects it does
better. On the first 100 frames of MOTS20's four street scenes, measured a week
earlier on another A100, SAM 3.1 scored 74.5 where SAM 3 scored 77.8, in three
fifths of the time (298 ms a frame against 491), and `PeopleTracker` 72.0 in 73
ms, or 78.5 in 432 ms looking at every frame.

Two more things showed. SAM 3.1's code stopped part way through one of the 56
videos with "No points are provided; please add points first", which is
[reported too](https://github.com/facebookresearch/sam3/issues/572); that video is
scored on the 32 frames it answered, and without it the scores are 43.7 and 54.3.
And on a 24 GB RTX 4090 it ran out of memory part way through six of the 56
with frames on the GPU, and through the first of those again with frames kept in
CPU memory. How fast it is depends on the processor more than SAM 3 does: on an earlier A100 machine it took 242 ms a frame where SAM 3
took 128.

```bash
pip install "sam3 @ git+https://github.com/facebookresearch/sam3@f1647e8"   # the commit these were measured at
uv run python bench/named.py --system sam3 --on-gpu --every-nth 4
uv run python bench/named.py --system sam3.1 --sam31 sam3.1_multiplex.pt --on-gpu --every-nth 4    # add --sam3-rules
```

### Several prompts on a camera

Most of a look's cost is encoding the picture, which every prompt of a camera
shares. SAM 3's tracker takes one prompt a session, so each prompt costs it a
full pass: 127 ms a frame for a phrase that names something in the video and 74
ms for one that names nothing (`bench/named.py --system sam3` reports both).

| prompts per camera | `Tracker`, ms per frame and prompt | SAM 3's tracker |
|---|---|---|
| one (the benchmark above) | 40.7 | 100.5 |
| a video's own phrases, 1.9 on average | 30.3 | 100.5 |
| 4, one of which names something | 26.6 | about 87 |
| 8, one of which names something | 16.9 | about 81 |

The first two rows are the benchmark, scored: with a video's phrases on one
camera `Tracker` gets 56.6. The last two are 8 cameras replaying videos whose own
phrase names something, each asked for that phrase and then others of the set,
which mostly name nothing in view. SAM 3's figure there is worked out from its
two costs, not run.

```bash
uv run python bench/named.py --compile --share
uv run python bench/people_load.py --data data/saco --compile --model sam2.1-large --cameras 8 --prompts 4   # and 8
```

### Cameras per GPU

Cameras replay, in a loop, the videos whose phrase names something, one prompt
each. Frames are read ahead on CPU threads, as live frames would already be
decoded, and a camera whose video starts over joins again as a new camera.

| model that follows | cameras | frames/s per camera | frames/s in total | step, mean / 95th percentile |
|---|---|---|---|---|
| SAM 2.1 large | 1 | 15.5 | 15.5 | 64 / 110 ms |
| | 4 | 3.3 | 13.3 | 302 / 375 ms |
| | 8 | 1.9 | 15.0 | 534 / 614 ms |
| | 16 | 1.0 | 16.4 | 976 / 1,085 ms |
| EdgeTAM | 1 | 29.1 | 29.1 | 34 / 82 ms |
| | 4 | 7.0 | 27.9 | 143 / 199 ms |
| | 8 | 3.7 | 29.4 | 273 / 319 ms |
| | 16 | 1.9 | 30.5 | 524 / 587 ms |

A look is not batched across cameras, so the total stays about the same however
many cameras share it: 16 frames a second with SAM 2.1 large and 30 with EdgeTAM,
which is 61 and 33 ms for each camera's frame. SAM 3's tracker takes 127 ms a
frame on such a video, one video at a time. A camera whose prompt names nothing
costs only its looks, 21 ms a frame against SAM 3's 74, which is why the
benchmark's average is below these.

```bash
uv run python bench/people_load.py --data data/saco --compile --model sam2.1-large --cameras 1,4,8,16 --prompts 1
uv run python bench/people_load.py --data data/saco --compile --cameras 1,4,8,16 --prompts 1
```

### Cameras that do not move

Twelve security cameras from [MEVA](https://mevadata.org) (a bus station, a
school, an office and a hospital; 1080p, scaled to 1280 pixels wide, 10 frames a
second), two 15-second windows from each, every window asked for "person", "car",
"backpack", "chair" and "door". Nobody has labelled these videos, so the reference
here is SAM 3's own tracker: the HOTA column says how closely `Tracker` reproduces
what SAM 3 answers, not how right either of them is. For scale, SAM 3 started one
frame earlier agrees with itself at 92.2. The settings were looked at on six of
the cameras; the table is the other six, 59 pairs.

| setting | agreement with SAM 3 (HOTA) | ms per frame and prompt | against SAM 3's 116.2 ms |
|---|---|---|---|
| `Tracker` | 76.3 | 38.1 | 3.0 times less |
| `still=True` | 75.0 | 23.3 | 5.0 times less |
| `still=True`, the five prompts of a window on one camera | 75.5 | 12.8 | 9.1 times less |
| the same, EdgeTAM follows | 71.6 | 8.1 | 14.3 times less |

`still=True` skips two fifths of the looks and of the following, and moves the
agreement by about a point. On the moving cameras of the benchmark above it
changes nothing: the same 9,141 looks and the same score, 56.3, for 1 ms a frame more spent comparing pictures.

Most of the distance to SAM 3 here is one rule. While it follows nothing on a
camera, SAM 3's tracker starts an object from any outline it reports, down to a
confidence of 0.5, where `Tracker` always asks for 0.7. Copying that rule raised
the agreement to 83.2 and lowered the score against human labels on the phrases
above by half a point, so `Tracker` does not copy it.

```bash
uv run python bench/named_still.py --again              # fetches the clips, labels them with SAM 3, then SAM 3 against itself
uv run python bench/named.py --data data/still --compile            # add --still, --share, --model edgetam
uv run python bench/named.py --data data/still --system sam3
```

### Memory over time

16 cameras, one prompt each, SAM 2.1 large following, for 19 minutes: GPU memory
peaked between 6.74 and 6.81 GB in every one of the minutes, host memory went from
6.2 to 6.3 GB, and a step took 0.94 to 1.03 seconds throughout, with 48 to 63
objects followed. SAM 3's tracker keeps every frame's output for every object and
grows with the video: on the 20-second videos above it peaked at 14.2 GB, and
[People](#memory-over-time) has it running out of 24 GB at frame 423 of a longer
one.

```bash
uv run python bench/people_load.py --data data/saco --compile --model sam2.1-large --cameras 16 --prompts 1 --minutes 20
```

## The server

`tamserve serve --compile` on another machine than the rest of this page: one RTX
4090 with an AMD EPYC 9684X (32 cores), PyTorch 2.15, CUDA 13.2. EdgeTAM follows.
Its cameras are RTSP streams, each a 720p clip looping at 30 frames a second from
an RTSP server on the same machine, and each asked for one or two things: "person"
and "laptop" in an office, "chicken" in a yard, "cat" in a garden, and so on, with
one to nine of them in view. Frames tracked are counted from `/api/events`. The
delay is from a frame being decoded to its masks reaching the server, as
`/api/cameras` reports it.

| cameras | frames tracked a second, in all | on each camera | answers behind the camera |
|---|---|---|---|
| 1 | 18.4 | 18.4 | 24 ms |
| 2 | 23.0 | 11.5 | 117 ms |
| 4 | 25.6 | 6.4 | 158 ms |
| 6 | 26.4 | 4.4 | 243 ms |
| 8 | 28.0 | 3.5 | 318 ms |
| 12 | 30.0 | 2.5 | 410 ms |

This is `Tracker`'s speed, as [Cameras per GPU](#cameras-per-gpu-1) has it: a look
is not shared between cameras, so the cameras divide about 25 to 30 frames a
second between them. The first camera, asked for two things, runs at the 18 frames
a second that `Tracker` reaches on a live clip with two prompts, and with one
thing to find it ran at 22. GPU memory went from 4.9 GB before any camera to 6.2
GB with twelve.

Watching costs nothing that shows here. With all twelve cameras on the page at
once the total stayed at 30.0 frames a second, and each camera's picture was drawn
2.5 times a second: once for every frame tracked.

Without `--compile` the server was ready in 16 seconds and tracked 14.8 frames a
second on one camera, 19.2 across six and 21.6 across twelve. Compiled, its first
start took 20.5 minutes and later ones 80 seconds.

**When things go wrong**, compiled:

| what was done | what happened |
|---|---|
| a camera's names were changed with one `PUT` | things were found under the new name 0.3 s later |
| one of six cameras had its stream stopped for 20 s | it said `disconnected` 0.4 s after the stream stopped, the other five carried on, and it was tracking again 12 s after the stream came back, which is how long its worker waits between tries by then |
| the worker process was killed, with twelve cameras | every camera said `waiting` at once; the worker was started again and they were tracking 78 s later (17 s without `--compile`) |
| the server was stopped and started again | it stopped in 3 s and left no process behind; it was ready in 80 s with its twelve cameras back from the `--cameras` file, and the first frame followed 0.2 s later |
| it was left running for 20 minutes with six cameras | 25.2 to 26.4 frames a second throughout; GPU memory stayed between 5,936 and 5,942 MB, and the memory of the server and its worker within 2 MB of where it started |

No frame came out of order at any point. All of it but the changed names and the stopped stream comes
from one script, which starts the server itself:

```bash
uv run python bench/server.py --steps 1,2,4,6,8,12 --camera office=rtsp://127.0.0.1:8554/office=person,laptop \
    --camera yard=rtsp://127.0.0.1:8554/yard=chicken ... -- --compile
uv run python bench/server.py --steps 6 --soak 20 --camera ... -- --compile
```

### Recorded video

`tamserve track --compile` on the same machine, twelve 720p clips of 8 to 10
seconds each, eight tracked at a time:

| asked for | frames tracked a second, in all | an hour of 30 frames-a-second video takes |
|---|---|---|
| "person" | 35.1 | 51 minutes |
| "person", "cat", "chicken", "laptop", with `--video` | 23.2 | 78 minutes |

Each file of tracks loads in `pycocotools`, and the area of every mask in it is
the area its annotation gives.

## On a Mac

One machine: an M4 Max MacBook Pro (36 GB, macOS 26.4, PyTorch 2.15), with
nothing else running. EdgeTAM, 16-bit numbers on the GPU, 720p frames, a box to
start each object. EdgeTAM's own code was timed on a clip of three people in an
office and tamserve on made-up frames of moving discs, which run at the clip's
speed. Why a Mac is served differently is in
[how-it-works.md](how-it-works.md#on-a-mac).

Frames a second in total across the cameras:

| | EdgeTAM's own code | tamserve | tamserve, next frames given |
|---|---|---|---|
| 1 camera, 1 object | 18.5 | 24 | 40 |
| 1 camera, 3 objects | 7.7 | 13 | 16 |
| 4 cameras, 1 object each | | 30 | 48 |
| 8 cameras, 1 object each | | 31 | 49 |

- **EdgeTAM's own code** is its video predictor as its authors run it on a Mac:
  32-bit, one video, loaded whole before it starts. In 16-bit it runs at 22.9
  and 12.7. It held 2.9 GB of GPU memory for 150 frames.
- **tamserve** is `engine.step(frames)`: the image encoder on the Neural Engine
  and everything else on the GPU. With `neural_engine=False` the four rows are
  22, 12, 24 and 23.
- **Next frames given** is `engine.step(frames, next_frames=upcoming)`.
- `Engine(predictor, compile="default")` takes the last column's first two rows
  to 48 and 18. At eight cameras, where both processors are already full, it
  adds nothing that shows: 49.
- With eight cameras both processors are full, and anything else the Mac is
  doing comes out of the frame rate. With a browser busy on the same machine,
  eight cameras fell from 49 to between 31 and 41.

```bash
uv run python bench/mac.py speed                      # add --objects 3, --compile default
```

### Live cameras on a Mac

The table above feeds frames as fast as they are tracked. Here each camera sends
30 frames a second on a clock, as a live one does, and a `Router` reads them:
one object on each, made-up 720p frames. A frame's encoding starts on the Neural
Engine when it arrives.

| | everything on the GPU | with the Neural Engine |
|---|---|---|
| 1 camera | 22 frames tracked a second, masks 64 ms after the frame arrived | 30, every frame, 44 ms |
| 2 cameras | 23 in total, 102 ms | 45, 84 ms |
| 4 cameras | 24, 189 ms | 45, 143 ms |
| 8 cameras | 24, 369 ms | 42, 270 ms |
| 1 camera, 3 objects | 12, 96 ms | 16, 96 ms |

The same Router with the engine encoding each frame only when it was stepped
tracked 24, 28 and 29 frames a second with one, two and four cameras, 59, 90
and 157 ms after they arrived. Other programs drawing on the screen take GPU
time from this: on repeats with an editor busy, two cameras gave 37 to 45 and
four gave 29 to 45.

```bash
uv run python bench/mac.py live                       # add --cameras 8, --objects 3
```

### Where a Mac's time goes

| | |
|---|---|
| the GPU's best: one 4,096 x 4,096 matrix product in 16-bit | 11.7 TFLOPS (trillion additions or multiplications a second) |
| what one object asks of it in one step | 105 billion of them, and 67 million attention weights through a softmax |
| what one object takes | 18.2 ms: 5.8 TFLOPS, half the GPU's best |
| a step with 1, 2, 4 and 8 objects, everything on the GPU | 46, 63, 99 and 174 ms |
| the image encoder for one frame | 13 ms on the Neural Engine, 20 ms on the GPU through PyTorch |

Every object costs the same 18 ms however many share a step, so the GPU is busy
with arithmetic and batching has nothing to save. Running at half its best on a
whole model, softmax and all, leaves little for other software to find: Apple's
own framework, MLX, ran the attention 10% faster. With the Neural Engine
encoding frames beside it, the GPU's 18 ms an object is the limit: 55 frames a
second, of which the engine reaches 40 with one camera and 49 with eight.

### Accuracy on a Mac

DAVIS 2017 val, scored as [above](#the-engine-against-stock), from frames as a
decoder gives them:

| | accuracy |
|---|---|
| everything on the GPU (`neural_engine=False`) | 0.8684 |
| image encoder on the Neural Engine | 0.8665 |
| for scale, an RTX 4090 | 0.8684 |

The Neural Engine's features differ from PyTorch's by 2% on average, and 19 of
the 30 videos score lower with them. The largest drops are 0.018 and 0.010.

```bash
uv run python bench/mac.py accuracy                   # after scripts/fetch_davis.sh
```

### Anything you name, on a Mac

`Tracker` on the same clip, its three people followed. A look by SAM 3 takes
0.75 seconds with one prompt, against 65 ms on an RTX 4090, and nearly all of it
is SAM 3's image encoder. So `look_every` decides the frame rate:

| prompts | a look every | frames a second |
|---|---|---|
| person | 3 frames, the default | 3.1 |
| person | 15 | 8.0 |
| person | 30 | 9.8 |
| person, laptop | 15 | 6.7 |

A step without a look takes 70 to 78 ms with three people.

### The same SAM 3

Meta's SAM 3 package runs on NVIDIA only, so off NVIDIA `Finder` runs the same
weights through Hugging Face's code
([how-it-works.md](how-it-works.md#following-what-you-name)). 48 frames from
twelve clips were shown to both, with 152 questions between them ("person",
"cup", "forklift", and a giraffe that is in none): Meta's on an RTX 4090, and
Hugging Face's on the Mac in 16-bit.

| | as Hugging Face documents it | as `Finder` calls it |
|---|---|---|
| questions answered with the same number of outlines | 140 of 152 | 150 of 152 |
| outlines only the Mac found | 14 | 1 |
| outlines only the RTX 4090 found | 2 | 1 |
| overlap of the outlines both found, mean | 0.960 | 0.998 |
| the worst of them | 0.833 | 0.987 |
| confidence, mean difference | 0.037 | 0.004 |
| the largest | 0.308 | 0.031 |

The two outlines still found on one side only are within 0.01 of the threshold
on both. `Tracker` with each finder, on the same RTX 4090 and the same EdgeTAM,
over 150 frames of three clips: the same number of objects on every frame, and
masks that overlap by 0.997, 0.997 and 0.999. Two runs of Meta's own code that
differ only in rounding (bf16 against fp16) overlap by 0.998, 0.998 and 0.999.

## Waiting inside a step

How often the CPU stops until the GPU has finished everything queued, in one
frame of steady tracking, as reported by
`torch.cuda.set_sync_debug_mode("warn")` (PyTorch notes that this mode does not
yet catch every such operation). Uncompiled.

| | EdgeTAM | SAM 2.1 tiny |
|---|---|---|
| stock predictor, per frame | 10 | 11 |
| tamserve, per step of 4 cameras | 1 | 1 |
| tamserve with `gpu_masks=True` | 0 | 0 |

Stock's ten are the masked writes in its prompt encoder, which run on every
frame whether or not there is a prompt; SAM 2.1's eleventh is a small copy to
the GPU while it builds the memory. The engine's one is the copy of the finished
masks to the CPU.

## Tried and not kept

| idea | what happened |
|---|---|
| CUDA graphs for every call | 220 instead of 130 frames/s at one camera, but 4 to 8% slower from 4 cameras up. Kept for calls of one or two rows only. |
| encoder in pieces of 8 or 16 beyond 8 frames | 3 to 8% slower than pieces of 4 from 16 cameras up (EdgeTAM); within 3% either way for SAM 2.1 |
| 64 objects per pass instead of 16 | the same speed, two more sizes to compile |
| two engines sharing the GPU through MPS | no faster than one engine with all the cameras |
| sharing the first self-attention across one camera's objects | exact, and 1.3x on memory attention with 10 objects per camera, but about 7% of such a step, for a copy of stock's attention loop. Not built. |
| folding the image encoder's branches and batch norms together | 13% faster, accuracy down 0.0022, one object lost |
| channels-last layout with cuDNN autotuning | 3% faster at a fixed batch size, slower when it changes; accuracy down 0.0013, two objects lost |
| two engines in one process, a thread each, for two GPUs | 1.3 to 1.6 times one GPU where two processes give 2: the threads take turns at Python's interpreter. Two engines compiling at once also stopped each other for good, on a lock inside PyTorch's autocast. |
| one engine per process, fed frames through a pipe, for two GPUs | 327 frames/s on two GPUs against 355 on one: every frame is copied on its way to the other process |

For `PeopleTracker`, on the same videos as [People](#people):

| idea | what happened |
|---|---|
| giving a person who returns their old number by appearance (colour, and the follower's own features under the mask) | harmful in a crowd: at a low threshold it merged different people, 63.3 HOTA to 50.8. No effect in homes. |
| asking SAM 3 again about a person a look missed, with their box as a hint | it agrees to almost anything: as many people found as SAM 3's own tracker, but only 43% of the outlines right |
| smaller looks, 672 pixels instead of 1008 | in a crowd it finds 76% of the people a full look finds. In homes, 1.3 HOTA lower for 9% less time. |
| a small detector (YOLOE) for most looks, SAM 3 only to confirm someone new | in a crowd YOLOE alone scored 62 to 64 HOTA against 69 to 75 with SAM 3, and 61% of looks still needed SAM 3 |
| a person detector (RF-DETR Large) as the finder in place of SAM 3, each new person started from its box | a tenth of a look's time and 1.3 GB of GPU memory against 4.5, but it finds fewer people and keeps ids worse: 84.2 HOTA in homes against 89.6, and 65 to 68 in a crowd against 72.5 to 78.7 |
| the rules of SAM 3's own video tracker: duplicates dropped, 10% overlap to match, restart a person only from a confident outline, drop someone new that most looks miss | no gain for people. In a crowd with a look at every frame, restarting less costs 1.4 HOTA and doubles the id switches; matching at 10% overlap cuts id switches from 18 to 6 at the same HOTA; all together, 0.4 to 1.2 lower |
| encoding again only the parts of the picture that changed since the last look | exact: not one outline differed in 480 looks. But it saves 3 to 17% of a look where the subject fills the frame, and was only worth more on one wide, still shot. |
| SAM 2.1 tiny as the follower | 0.7 HOTA higher in homes at 1.4 times the cost |

For `Tracker`, on the videos of [Anything you name](#anything-you-name) and the 40
its settings were chosen on:

| idea | what happened |
|---|---|
| SAM 3 looking at every frame, without the rules of its own tracker | it found more than SAM 3's tracker (66% of what was there against 60%) and was right half as often (36% against 67%). The rules are what the difference was. |
| a look on every frame of a doubtful new object's first 15 | 55.4 against 56.1 |
| restarting an object from an outline at most every 16th frame, as SAM 3 does | no gain: 57.0 to 56.4 on the 40 videos, 57.0 to 58.5 on a smaller set of household objects |
| on a camera that does not move, encoding again only the parts of the picture that changed | 17% of the picture needed encoding and a look got a fifth cheaper, but agreement with SAM 3 fell by a point, and with `still=True` on it saved nothing more |
| a small model, taught by SAM 3 on each camera, to say when to look | it missed 6 of 32 new objects. A look whenever the picture changes sees 93% of them within 3 frames. |
| a pruned copy of SAM 3's image encoder (DART, 16 of its 32 blocks) as the finder | 3 to 7 HOTA lower; the full encoder looking every 5th frame beats it looking every 3rd, at the same cost |
| EfficientSAM3's small models as the finder | 17 to 30 HOTA lower, for a look 2.1 to 2.7 times cheaper |
| on a Mac, MLX (Apple's own framework) in place of PyTorch for memory attention | 10% faster on that one operation in 16-bit, which is 6% of a step, for rewriting Meta's model code |
| on a Mac, the memory encoder on the Neural Engine too | 5.6 ms an object against the GPU's 4.3 to 5.0, and 9% off PyTorch's result |
| on a Mac, the model on smaller pictures (768 pixels a side, not its own 1,024) | 1.8 times the speed, and 0.016 of accuracy on DAVIS 2017 (0.8526) |
| on a Mac, a live worker taking each camera's very newest frame, encoded yet or not | 30 frames a second in total with two cameras against 45: every round the GPU waited for a frame that had just arrived |
| on a Mac, Meta's own SAM 3 package | it names the NVIDIA device in 52 places and does not import |

## Reproducing the numbers

```bash
git clone https://github.com/aryamandarda/tamserve.git && cd tamserve
uv sync --group dev --group bench
uv run pytest                                   # 89 tests on a CPU, 97 with an NVIDIA GPU, 92 on a Mac
scripts/fetch_davis.sh                          # DAVIS 2017, 833 MB, for the accuracy benchmark

uv run python bench/throughput.py --arms procs-compiled --procs 1,2,4,8                    # stock
uv run python bench/throughput.py --arms engine-procs --procs 1 --sizes 1,2,4,8,16,32,64   # tamserve
uv run python bench/accuracy.py --compile best     # add --model sam2.1-tiny and so on
uv run python bench/memory.py
uv run python bench/mac.py speed                # on an Apple-silicon Mac; and: bench/mac.py accuracy
uv run python bench/engine_profile.py --stages
uv run --with opencv-python-headless python bench/live.py --video your-video.mp4   # the live loop
uv run --with opencv-python-headless python bench/router.py --video your-video.mp4 --gpus 0,1   # several GPUs
# and over other machines: --workers host:port,... --token-file token --source rtsp://camera-address

uv pip install sam2                                # Meta's current SAM 2 code, for the SAM 2.1 comparison
uv run python bench/throughput.py --model sam2.1-tiny --stock sam2 --arms procs-compiled --procs 1,2,4,8
uv run python bench/accuracy.py --model sam2.1-tiny --stock sam2

# Tracker and PeopleTracker against SAM 3's own tracker (SAM 3's weights are gated: hf auth login first)
uv pip install "sam3 @ git+https://github.com/facebookresearch/sam3@f1647e8d0c1d280991f4d1b7d974c2704537fe66" \
    "setuptools<81" einops psutil pycocotools scipy tabulate remotezip
scripts/setup_trackeval.sh                         # the scorer
uv run python bench/people_homes.py                # the 116 home videos, a 12.7 GB download
uv run python bench/people.py --data data/homes --compile                 # PeopleTracker
uv run python bench/people.py --data data/homes --system sam3             # SAM 3's own tracker
uv run python bench/people_load.py --data data/homes --compile            # cameras per GPU
uv run python bench/named_saco.py                  # 117 of SA-Co/VEval's videos (gated too), a 30 GB stream
uv run python bench/named.py --compile                                    # Tracker
uv run python bench/named.py --system sam3                                # SAM 3's own tracker
uv run python bench/people_load.py --data data/saco --compile --prompts 4 --model sam2.1-large   # cameras per GPU
```

The stock arms need NVIDIA MPS (`nvidia-cuda-mps-control`), which the benchmark starts and stops itself. `--stock sam2-vos` uses the compiled mode that ships with Meta's code, which needs PyTorch 2.5.1; `--stock sam2` compiles Meta's code the way the other stock is compiled and runs on current PyTorch.
