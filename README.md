<div align="center">

# Lane Detection and Departure Warning

**Finds the lane in dashcam video and warns when the car starts to leave it. No deep learning, just classic computer vision in C++.**

![C++](https://img.shields.io/badge/C++-17-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4_|_5-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Method](https://img.shields.io/badge/method-Hough_transform-6B6B6B?style=flat-square)

<br>

<img src="assets/lane_warning.gif" alt="Three driving clips. Normal driving stays green, a car too far to the right and a car drifting left at dusk turn red with an alarm" width="900">

<sub>Real driving video. Green: in the lane. Amber: close to the line. Red: leaving the lane.</sub>

</div>

## In Short

| ✅ Lane accepted | 🚨 Departure alarm | ⚡ Speed |
|:---:|:---:|:---:|
| **88–100%** of frames | **4 of 4** drifts caught | **43–58 FPS** |
| 0–13% in the version before, on the same five clips | No false alarms in normal driving. Measured on synthetic video | Full HD video, one CPU thread. 174–243 FPS on an Apple Silicon Mac |

## The Main Finding

<div align="center">
<img src="assets/lane_before_after.png" alt="Same dusk frame before and after. Before, the lines were found but rejected. Below, the share of accepted frames rises from 0-13% to 88-100% in five clips" width="860">
</div>

**The old version already found the right lines. Its own checks were throwing them away.** So we fixed the checks instead of making the search looser:

| Why good lines were rejected | What we changed |
|:---|:---|
| Dashed lines have gaps, and the check often landed in one | Check the whole line, and a few pixels to each side |
| White paint is not very bright at dusk or in shadow | Compare the paint with the road around it, not with a fixed brightness |
| Tracking gave up after 4 frames without a line | Keep tracking for 12 frames and predict where the line goes |
| Only one left and right pair was tried | Try every pair and keep the best one that passes |

"Accepted" means that the lines passed the program's checks. Real video has no labels, so we measured accuracy on synthetic video:

| Synthetic video, bright and dark | Before | After |
|:---|:---:|:---:|
| Lane accepted | 50.7% / 0% | **86.4% / 84.3%** |
| Accepted lanes within 30 px of the true position | 100% / – | 98.6% / 99.8% |
| Drifts that raised the alarm | 0 of 4 | **4 of 4**, within 5 frames |
| False alarms in normal driving | 0 | 0 |

## How It Works

```mermaid
flowchart LR
    A["Find lines<br/>Canny edges +<br/>Hough transform"] --> B["Check each pair<br/>shape and color"]
    B --> C["Accept the lane<br/>or say it is unsure"]
    C --> D["Measure the gap<br/>to each line"]
    D --> E["Normal, caution<br/>or alarm"]
    C -->|"lane width and position"| B
```

- **Caution** when about 40 cm is left to the line, **alarm** at about 7 cm. Both are set as a share of the lane width, so they adapt to different cameras.
- **A fast sideways move counts as a lane change**, so there is no alarm.
- **If the lines are unclear, it says so** instead of guessing.

## Build and Run

**Linux or macOS**, with OpenCV 4 or 5 (write `opencv5` if that is the name on your system):

```bash
g++ -O2 -std=c++17 main.cpp lane_detector.cpp lane_warning.cpp -o lane_demo \
    $(pkg-config --cflags --libs opencv4)

./lane_demo video.mp4                                # show the result
./lane_demo video.mp4 --out result.mp4 --csv log.csv # also save a video and a log
./lane_demo 0                                        # webcam
```

Press `d` to see the edges and the color mask, and `q` or `ESC` to quit.

<details>
<summary><b>Windows and other options</b></summary>

<br>

**Visual Studio 2022:** add `main.cpp`, `lane_detector.cpp` and `lane_warning.cpp` to one project, link OpenCV 4.12, and build in Release x64. Do not add `tools/video_analysis_v2.cpp` to the same project, because it has its own `main()`.

| Option | What it does |
|:---|:---|
| `--no-show` | Runs without a window |
| `--no-sound` | Turns off the beep that marks a departure |
| `--debug` | Starts with the edge and color views open |

A summary is printed at the end: how often the lane was accepted, why it was rejected, warnings, and speed.

</details>

## Limitations

- **A slow lane change looks like drifting.** The program cannot see the turn signal, so it raises the alarm. The dusk clip above is one example.
- **No accuracy figure for real roads.** We checked sample frames by eye, but the clips have no labels.
- **Not tested at night, in rain or in tunnels.**
- **Lines are treated as straight**, so sharp curves can fail.
- **Worn paint at dusk is the hardest case.** About 13% of those frames stay "unsure".

## Files

| File | Contents |
|:---|:---|
| [`lane_detector.cpp`](lane_detector.cpp) | Finds, checks and tracks the lane |
| [`lane_warning.cpp`](lane_warning.cpp) | Decides between normal, caution, alarm and lane change |
| [`main.cpp`](main.cpp) | Demo program: reads video, draws the result, saves video and log |
| [`demo.mp4`](demo.mp4) | One-minute demo |
| [`demo_mac/`](demo_mac) | Full results for all five clips. Licence plates are blurred in every video |
| [`lane_detection_report.pdf`](lane_detection_report.pdf) | Full report (16 pages, in Korean) |
| [`tools/`](tools) | Batch analysis tool. Build it separately and change its folder paths first |

<sub>Team project. This is version 5, built on version 4, which a teammate wrote.</sub>
