# Project #2 - Automatic Lane Detection For Smart Car (Hough Transform, V5)

## Files
- lane_detector.h / .cpp : candidate detection (Canny -> ROI -> HoughLinesP), geometry + color validation, EMA tracking
- lane_warning.h / .cpp  : lane departure warning (lane-width-ratio thresholds, hysteresis, lane-change intent estimate)
- main.cpp               : demo program (video in -> overlay, FPS, mp4/csv out)
- demo.mp4               : demo video from the real driving clips (clip4 normal -> clip1 departure -> clip2 right departure -> clip3 dusk departure -> city lane change)
- lane_detection_report.pdf : report
- tools/video_analysis_v2.cpp : batch analysis tool (has its own main() -> build as a SEPARATE project, paths are hard-coded)

## Build
Linux / macOS (OpenCV 4 or 5; use `opencv5` in pkg-config if that is what `pkg-config --list-all | grep opencv` shows):
    g++ -O2 -std=c++17 main.cpp lane_detector.cpp lane_warning.cpp -o lane_demo $(pkg-config --cflags --libs opencv4)
Visual Studio 2022: add main.cpp, lane_detector.cpp, lane_warning.cpp to one project, link OpenCV 4.12, build Release x64.
Do NOT add tools/video_analysis_v2.cpp to the same project (duplicate main()).

## Run
    ./lane_demo clip1.mp4                                 # show window
    ./lane_demo clip1.mp4 --out demo.mp4 --csv log.csv    # also save result video + per-frame log
    ./lane_demo clip1.mp4 --no-show --out demo.mp4        # headless
    ./lane_demo 0                                         # webcam
Sound: one beep when a DEPARTURE state begins (Windows Beep(), terminal bell elsewhere). Only when a window is shown; with --no-show (batch) no sound is played. --no-sound disables it.
Keys: d = toggle debug insets (ROI edges / color mask), ESC or q = quit.
At exit a SUMMARY is printed: recognition rates, validation failure reasons, warning counts, average ms/frame and FPS.
- demo_mac/ : full-length result videos for all 5 clips, recorded on macOS (Apple Silicon, OpenCV 5); the on-screen FPS is from that run
