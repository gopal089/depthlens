# How small can the depth model get?

A study of compressed versions of Depth Anything V2 Small in Core ML, measured on one Mac on
23 and 24 December 2026.

**Short answer: use the 8-bit palette version.** It is half the size of the original Core ML
model (25.1 MB instead of 49.6 MB), gives almost the same depth, and is 7.6% faster on the
Neural Engine setting.

- **int8**, the version in the app today, is almost exactly the same size and also passes every
  limit. Choosing between the two is a choice between speed and memory.
- **All three versions below 8 bits** failed on accuracy.

## What was tested

The model is made of about 25 million numbers, called weights. The original Core ML version
stores each weight in 16 bits. Compressing it means storing each weight in fewer bits: the file
gets smaller, but the numbers get rounded.

| Version | How it stores a weight |
|---|---|
| float16 | 16 bits. This is the starting point |
| int8 | 8 bits, in evenly spaced steps. This is the version in the app today |
| 8-bit palette | 8 bits: a position in a list of 256 shared values |
| 6-bit palette | 6 bits: a position in a list of 64 shared values |
| 4-bit linear | 4 bits, in evenly spaced steps, with a new step size for every 32 weights |
| 4-bit palette | 4 bits: a position in a list of 16 shared values |

A palette works like painting by numbers. Each table of weights gets its own short list of
values, and every weight only stores the number of the value it uses.

A few of the 105 weight tables could not be compressed with the installed tools and stayed at 16
bits: five small ones in the palette versions, and four in the 4-bit linear version, including the
model's first layer.

## The rule

The limits were fixed before the new versions were made. Pick the **smallest** version that
passes all three:

1. Correlation with the original PyTorch model of at least 0.999, on every photo.
2. Mean difference from the original of at most 0.005, on every photo.
3. At most 5% slower than float16 on the Neural Engine setting.

*Correlation* says whether two depth maps rise and fall together; 1 is perfect. *Mean difference*
is the average gap per pixel; 0.005 is half a percent of the depth range. The *Neural Engine* is
the part of Apple's chips made for AI models.

## Results

| Version | Size | Lowest correlation | Largest mean difference | Photos passed | Time per photo | Peak memory | Result |
|---|---|---|---|---|---|---|---|
| *Limit* | | *0.999 or more* | *0.005 or less* | *9 of 9* | *44.9 ms or less* | | |
| float16 | 49.65 MB | 0.99997 | 0.0029 | 9 of 9 | 42.8 ms | 118 MB | Pass |
| int8 | 25.12 MB | 0.99982 | 0.0041 | 9 of 9 | 42.3 ms | 92 MB | Pass |
| **8-bit palette** | 25.11 MB | 0.99976 | 0.0041 | 9 of 9 | 39.5 ms | 99 MB | **Pass, recommended** |
| 6-bit palette | 18.92 MB | 0.99882 ✗ | 0.0117 ✗ | 6 of 9 ✗ | 39.5 ms | 91 MB | Fail: accuracy |
| 4-bit linear | 15.30 MB | 0.98732 ✗ | 0.0265 ✗ | 0 of 9 ✗ | 78.2 ms ✗ | 187 MB (rough) | Fail: accuracy and speed |
| 4-bit palette | 12.76 MB | -0.06411 ✗ | 0.4006 ✗ | 0 of 9 ✗ | 39.5 ms | 87 MB | Fail: accuracy |

- Accuracy is the worst result over 9 photos and 4 compute settings. A compute setting says which
  chips Core ML may use.
- Time and memory are for the Neural Engine setting. Time is only the model itself, without opening
  the photo. Memory is what the model adds while it runs.
- All six versions also worked with the network blocked, on every setting, and gave exactly the same
  depth map of the sample photo as online.

![Bar chart of the six versions. Size on disk: float16 49.6 MB, int8 25.1, 8-bit palette 25.1, 6-bit palette 18.9, 4-bit linear 15.3, 4-bit palette 12.8. Depth error, limit 0.005: float16, int8 and the 8-bit palette stay below it; the 6-bit palette, 4-bit linear and 4-bit palette go over it. Time per photo, limit 44.9 ms: only 4-bit linear goes over it, with 78.2 ms. Peak memory: int8 92 MB, 8-bit palette 99 MB, float16 118 MB.](compression-study-chart.png)

## Recommendation

Three versions pass. The smallest of them is the 8-bit palette, so the rule picks the **8-bit
palette**.

But it wins by only 0.01 MB. **In plain words, int8 and the 8-bit palette are almost exactly the
same size**, so size is no reason to prefer either one. What separates them is speed and memory:

| Neural Engine setting | int8 | 8-bit palette | Better |
|---|---|---|---|
| Size on disk | 25.12 MB | 25.11 MB | Same |
| Largest mean difference (all settings) | 0.0041 | 0.0041 | Same |
| Time per photo | 42.3 ms | 39.5 ms | 8-bit palette, by 2.7 ms (6%) |
| Peak memory | 92 MB | 99 MB | int8, by 7 MB |
| Very first load | 7.2 s | 2.2 s | 8-bit palette, by 5 s |

- **Choose the 8-bit palette for speed.** This is the recommendation. It was faster in all five
  rounds, and 7 MB of extra memory is a small price.
- **Choose int8 if memory is tight.** It is also already in the app, so there is no rush to change.

The very first load is when Core ML prepares a new model for the chip. It happens once; later
loads of these two versions take less than 0.1 seconds. It was not part of the rule.

On the CPU alone, the two versions are about equally fast and need about the same memory. On the
GPU setting the trade-off is the same: the 8-bit palette is 2 ms faster and needs 43 MB more.

The app still uses int8. Nothing in it was changed. Before switching, the 8-bit palette should be
tested inside the app, and on a real Vision Pro if possible. This command makes the recommended
version and saves it as `models/study/DepthAnythingV2Small_palette8.mlpackage`:

```bash
.venv-coreml/bin/python src/study_make_versions.py --only palette8
```

## Why the smaller versions failed

Fewer bits mean coarser rounding, and the depth error grows with it:

| Version | Rounding changed the weights by | Largest mean difference | Photos passed |
|---|---|---|---|
| 8-bit palette | 0.7% | 0.0041 | 9 of 9 |
| int8 | 1.0% | 0.0041 | 9 of 9 |
| 6-bit palette | 3.1% | 0.0117 | 6 of 9 |
| 4-bit linear | 11.6% | 0.0265 | 0 of 9 |
| 4-bit palette | 12.1% | 0.4006 | 0 of 9 |

To check that the rounding is really to blame, the rounded weights were written back as normal
16-bit numbers and tested again. The depth errors stayed almost the same. So the accuracy is lost
in the rounding, not in the way Core ML runs a compressed model. There is one exception, in the
last point below.

- **6-bit palette: close, but over the limit.** Its depth maps look right to the eye, and it
  passes on the six similar photos. On the other three, the mean difference goes up to 0.0117,
  more than twice the limit. It is also no faster than the 8-bit palette.
- **4-bit linear: too rough, and slow.** The scene is easy to recognise, but some objects look
  patchy. It is also 83% slower than float16. On the Neural Engine setting, Core ML planned to run
  224 of its 388 operations on the CPU instead, which is probably why.
- **4-bit palette: the depth map falls apart.** The weak spot is the model's first layer, which
  turns the photo into numbers for all the other layers. Rounding only that layer to 16 values was
  enough to ruin the depth map. With that layer left alone the result was much better, but it still
  failed on every photo. On the CPU alone there is a second problem: the output is random-looking
  noise. The same rounded weights, written back as 16-bit numbers, do not give that noise. So it
  comes from the way Core ML runs this version on the CPU.

## Limits of this study

- **One Mac.** Everything was measured on one Apple M5 Mac. Other Macs, iPhones and the Vision Pro
  were not tested, and could give other speeds or even another winner.
- **Measured in Python.** The timings include a small overhead that is the same for every version.
  The app is written in Swift, so its times will be different.
- **Nine photos, and six of them are similar.** The 6-bit palette passed on those six and failed on
  the other three, so the choice of photos matters. Both 8-bit versions reached 0.0041 with a limit
  of 0.005. That is a small margin, and a harder photo could go over it.
- **Only a few ways to compress.** Each size was tried with one or two methods. A more careful
  6-bit or 4-bit method might still pass; this study does not rule that out.
- **Accurate means close to the original model.** It does not mean that the depth itself is right.
  Photos that are not square were squeezed into a square for both models.
- **Memory is approximate.** The totals are upper estimates, and they leave out Apple's background
  services. A second small program, written in Swift, agreed within about 6 MB for int8 and the
  palettes. It did not agree for float16 on the GPU setting (711 MB of app memory instead of 617)
  or for 4-bit linear (up to twice as much), so those numbers are rough. The 7 MB between int8 and
  the 8-bit palette is small, but it showed up in every round and in both programs.
- **The offline check has a gap.** The network was blocked for the test program, but not for
  macOS's own background services, which do part of the work for the Neural Engine. A check about
  once a second saw no connections from them. Only a test with Wi-Fi turned off would settle it.

## More numbers

**Time per photo in milliseconds**, and in brackets how much it varied between the five rounds:

| Version | CPU only | CPU + GPU | CPU + Neural Engine | All |
|---|---|---|---|---|
| float16 | 61.3 (1.8%) | 84.4 (1.2%) | 42.8 (0.9%) | 42.8 (0.1%) |
| int8 | 61.1 (5.3%) | 65.8 (1.5%) | 42.3 (0.7%) | 42.3 (0.4%) |
| 8-bit palette | 61.4 (2.3%) | 63.6 (1.8%) | 39.5 (0.9%) | 39.4 (0.3%) |
| 6-bit palette | 61.0 (2.1%) | 63.4 (1.3%) | 39.5 (1.1%) | 39.5 (0.7%) |
| 4-bit linear | 72.2 (0.3%) | 86.8 (1.8%) | 78.2 (0.1%) | 78.3 (1.7%) |
| 4-bit palette | 44.5 (3.0%) | 64.3 (2.2%) | 39.5 (0.8%) | 39.5 (0.7%) |

**Peak memory added by the model in MB**, and in brackets the same for the very first load:

| Version | CPU only | CPU + GPU | CPU + Neural Engine | All |
|---|---|---|---|---|
| float16 | 104 (113) | 679 (687) | 118 (129) | 117 (129) |
| int8 | 103 (114) | 439 (438) | 92 (108) | 93 (108) |
| 8-bit palette | 101 (115) | 482 (479) | 99 (107) | 100 (109) |
| 6-bit palette | 103 (115) | 482 (482) | 91 (100) | 92 (102) |
| 4-bit linear | 176 (187) | 475 (475) | 187 (194) | 188 (191) |
| 4-bit palette | 61 (71) | 457 (457) | 87 (96) | 87 (95) |

On the CPU alone, int8 and the 8-bit and 6-bit palettes need as much memory as float16, because
Core ML unpacks their weights to full size first.

**Largest mean difference per photo**, over all four settings (✗ means it fails a limit):

| Photo | float16 | int8 | 8-bit palette | 6-bit palette | 4-bit linear | 4-bit palette |
|---|---|---|---|---|---|---|
| Office (sample photo) | 0.0029 | 0.0041 | 0.0041 | 0.0080 ✗ | 0.0265 ✗ | 0.3281 ✗ |
| Similar outdoor photo 1 | 0.0006 | 0.0011 | 0.0010 | 0.0027 | 0.0120 ✗ | 0.3357 ✗ |
| Similar outdoor photo 2 | 0.0006 | 0.0010 | 0.0009 | 0.0027 | 0.0125 ✗ | 0.3952 ✗ |
| Similar outdoor photo 3 | 0.0005 | 0.0018 | 0.0009 | 0.0035 | 0.0087 ✗ | 0.3820 ✗ |
| Similar outdoor photo 4 | 0.0011 | 0.0012 | 0.0015 | 0.0027 | 0.0120 ✗ | 0.3620 ✗ |
| Similar outdoor photo 5 | 0.0007 | 0.0020 | 0.0012 | 0.0028 | 0.0135 ✗ | 0.4006 ✗ |
| Similar outdoor photo 6 | 0.0007 | 0.0016 | 0.0010 | 0.0041 | 0.0117 ✗ | 0.3715 ✗ |
| Animal photo 1 | 0.0012 | 0.0025 | 0.0030 | 0.0117 ✗ | 0.0183 ✗ | 0.2738 ✗ |
| Animal photo 2 | 0.0017 | 0.0036 | 0.0034 | 0.0055 ✗ | 0.0230 ✗ | 0.3919 ✗ |

## How it was measured

- **Machine:** Apple M5, 16 GB of memory, macOS 27.2.1, plugged in for the speed and memory tests.
  Python 3.12.3, coremltools 9.0, torch 2.7.0.
- **Accuracy** ([study_accuracy.py](../src/study_accuracy.py)): PyTorch and Core ML got exactly the
  same pixels, and both depth maps were scaled to 0–1 before comparing them.
- **Speed** ([study_speed.py](../src/study_speed.py)): 5 warm-up runs, then 50 timed runs, in 5 rounds
  with a shuffled order. The tables show the middle round. In 13 of the 120 tests other programs were
  still busy; leaving those out changes no Neural Engine result by more than 0.1 ms.
- **Memory** ([study_memory.py](../src/study_memory.py)): a fresh process for every test, models
  compiled beforehand, and the middle of 3 rounds.
- **Offline** ([study_offline.py](../src/study_offline.py)): each version was opened as new and run
  with the network blocked.
- **Failures** ([study_why.py](../src/study_why.py)): the rounding checks described above.

The README's older timings, such as 44.7 ms for int8, come from one session on 19 December. This
study measured again, in five rounds, and its numbers are a little lower.

To repeat it, set up `.venv-coreml` as the README describes, then run these in order:

```bash
.venv-coreml/bin/python src/convert_coreml.py --int8     # float16 and int8
.venv-coreml/bin/python src/study_make_versions.py       # the four new versions
.venv-coreml/bin/python src/study_check_versions.py      # does every version load and run?
.venv-coreml/bin/python src/study_accuracy.py
.venv-coreml/bin/python src/study_speed.py --plan        # which chips Core ML plans to use
.venv-coreml/bin/python src/study_speed.py               # about 25 minutes, with the Mac plugged in
.venv-coreml/bin/python src/study_memory.py              # about 10 minutes
.venv-coreml/bin/python src/study_offline.py
.venv-coreml/bin/python src/study_why.py
.venv-coreml/bin/python src/study_chart.py               # draws the chart in this report
```

The eight extra photos are private and not in this repository. Put your own in `samples/study/`,
which git ignores; the accuracy numbers will then be different. The tests also leave Core ML cache
files behind, about 9 GB on this Mac, in `~/Library/Caches/org.python.python/`.
