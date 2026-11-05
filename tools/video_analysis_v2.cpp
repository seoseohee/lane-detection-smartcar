
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "lane_detector.h"
#include "lane_warning.h"

using namespace std;
using namespace cv;

namespace fs = std::filesystem;

namespace {

    // ============================================================
    // 1. Configuration
    // ============================================================

    const fs::path VIDEO_DIR =
        R"(C:\Users\SM-PC\OpenCV412\videos)";

    const fs::path OUTPUT_DIR =
        R"(C:\Users\SM-PC\OpenCV412\project\assignment3\analysis_results_v5)";

    const vector<string> VIDEO_NAMES = {
        "clip1.mp4",
        "clip2.mp4",
        "clip3.mp4",
        "clip4.mp4",
        "videoplayback_(1).mp4"
    };

    constexpr int W = 960;
    constexpr int H = 540;

    constexpr bool SHOW_WINDOW = true;
    constexpr bool SAVE_VIDEO = true;
    constexpr bool SAVE_IMAGES = true;

    constexpr int SAMPLE_INTERVAL_SEC = 5;
    constexpr int MAX_SUSPICIOUS_IMAGES = 30;
    constexpr int SUSPICIOUS_GAP_FRAMES = 30;

    constexpr int HIGH_HOUGH_COUNT = 80;
    constexpr float CENTER_JUMP_RATIO = 0.12f;

    using Clock = chrono::steady_clock;

    // ============================================================
    // 2. Utilities
    // ============================================================

    double elapsedMs(Clock::time_point start) {
        return chrono::duration<double, milli>(
            Clock::now() - start
        ).count();
    }

    string formatNumber(double value, int precision = 2) {
        ostringstream ss;
        ss << fixed << setprecision(precision) << value;
        return ss.str();
    }

    string csvEscape(const string& value) {
        string result = "\"";

        for (char c : value) {
            if (c == '"')
                result += "\"\"";
            else
                result += c;
        }

        return result + "\"";
    }

    double percentage(int count, int total) {
        return total > 0
            ? 100.0 * count / total
            : 0.0;
    }

    struct RunningStats {
        vector<double> values;

        void add(double value) {
            values.push_back(value);
        }

        double average() const {
            if (values.empty())
                return 0.0;

            return accumulate(
                values.begin(),
                values.end(),
                0.0
            ) / values.size();
        }

        double percentile(double p) const {
            if (values.empty())
                return 0.0;

            vector<double> sorted = values;
            sort(sorted.begin(), sorted.end());

            double pos = p * (sorted.size() - 1);
            size_t lo = (size_t)floor(pos);
            size_t hi = (size_t)ceil(pos);
            double t = pos - lo;

            return sorted[lo] * (1.0 - t) +
                sorted[hi] * t;
        }
    };

    // ============================================================
    // 3. Warning / Pair Utilities
    // ============================================================

    string warningToString(WarningState state) {
        return LaneWarning::toString(state);   // V5: LANE_CHANGE 상태 포함
    }

    Scalar warningColor(WarningState state) {
        switch (state) {
        case WarningState::LEFT_DEPARTURE:
        case WarningState::RIGHT_DEPARTURE:
            return Scalar(0, 0, 255);

        case WarningState::LEFT_CAUTION:
        case WarningState::RIGHT_CAUTION:
            return Scalar(0, 220, 255);

        case WarningState::LIMITED_VISIBILITY:
        case WarningState::NO_LANE:
            return Scalar(0, 165, 255);

        default:
            return Scalar(0, 255, 0);
        }
    }

    bool isCaution(WarningState state) {
        return state == WarningState::LEFT_CAUTION ||
            state == WarningState::RIGHT_CAUTION;
    }

    bool isDeparture(WarningState state) {
        return state == WarningState::LEFT_DEPARTURE ||
            state == WarningState::RIGHT_DEPARTURE;
    }

    bool bothCandidatesFound(const LaneResult& lane) {
        // V5: 점선 간격 동안에도 최근 관측된 추적선은 후보로 인정 (usable)
        return lane.left.usable && lane.right.usable;
    }

    string detectionToString(const LaneResult& lane) {
        const bool left = lane.left.valid && lane.left.observed;
        const bool right = lane.right.valid && lane.right.observed;
        if (left && right) return "BOTH CANDIDATES FOUND";
        if (left) return "LEFT CANDIDATE ONLY";
        if (right) return "RIGHT CANDIDATE ONLY";
        if (lane.left.valid || lane.right.valid) return "TRACKING ONLY";
        return "NO CANDIDATES";
    }

    string validationToString(const LaneResult& lane) {
        // V5: 실패 원인(GEOMETRY_FAILED / COLOR_FAILED / CONFIDENCE_FAILED) 을 그대로 표시
        return lane.validationReason;
    }

    bool recognitionConfirmed(const LaneResult& lane) {
        return lane.recognition == Recognition::CONFIRMED;
    }

    string recognitionToString(const LaneResult& lane) {
        if (recognitionConfirmed(lane)) return "CONFIRMED";
        if (bothCandidatesFound(lane)) return "REVIEW REQUIRED";
        if ((lane.left.valid && lane.left.observed) ||
            (lane.right.valid && lane.right.observed))
            return "PARTIAL DETECTION";
        return "NOT DETECTED";
    }

    Scalar validationColor(const LaneResult& lane) {
        if (!bothCandidatesFound(lane)) return Scalar(170, 170, 170);
        return lane.pairValid ? Scalar(0, 255, 0) : Scalar(0, 0, 255);
    }

    Scalar recognitionColor(const LaneResult& lane) {
        if (recognitionConfirmed(lane)) return Scalar(0, 255, 0);
        if (bothCandidatesFound(lane)) return Scalar(0, 165, 255);
        return Scalar(0, 220, 255);
    }

    // Pair status is kept for legacy CSV/statistics compatibility.
    string pairToString(const LaneResult& lane) {
        if (lane.pairValid) return "PAIR VALID";
        if (lane.pairRejected) return "PAIR INVALID";
        return "SINGLE / NO LANE";
    }

    WarningResult evaluateValidatedWarning(
        LaneWarning& warning,
        const LaneResult& lane
    ) {
        // V5: 게이트(검증 통과 여부)와 유예(grace)·히스테리시스는 LaneWarning 내부에서 처리
        return warning.evaluate(lane);
    }

    // ============================================================
    // 4. Statistics
    // ============================================================

    struct VideoStats {
        string name;

        int width = 0;
        int height = 0;
        double sourceFps = 0.0;
        int frames = 0;

        int leftObserved = 0;
        int rightObserved = 0;
        int bothObserved = 0;
        int eitherObserved = 0;
        int noneObserved = 0;

        int leftAvailable = 0;
        int rightAvailable = 0;
        int bothAvailable = 0;

        // V4 pair validation
        int pairValidFrames = 0;
        int pairRejectedFrames = 0;
        int bothObservedValidFrames = 0;
        int reviewRequiredFrames = 0;

        int normalFrames = 0;
        int cautionFrames = 0;
        int departureFrames = 0;
        int limitedFrames = 0;
        int noLaneFrames = 0;

        int cautionEvents = 0;
        int departureEvents = 0;

        int missingRuns = 0;
        int currentMissing = 0;
        int maxMissing = 0;

        int suspiciousFrames = 0;
        int highHoughFrames = 0;
        int centerJumpFrames = 0;

        long long totalRawHough = 0;
        long long totalFiltered = 0;

        RunningStats detectTimes;
        RunningStats warningTimes;
        RunningStats loopTimes;

        double wallSeconds = 0.0;
    };

    void updateMissingRun(VideoStats& stats, bool missing) {
        if (!missing) {
            stats.currentMissing = 0;
            return;
        }

        if (stats.currentMissing == 0)
            stats.missingRuns++;

        stats.currentMissing++;

        stats.maxMissing = max(
            stats.maxMissing,
            stats.currentMissing
        );
    }

    void updateWarningStats(
        VideoStats& stats,
        WarningState current,
        WarningState previous,
        bool hasPrevious
    ) {
        switch (current) {
        case WarningState::NORMAL:
            stats.normalFrames++;
            break;

        case WarningState::LEFT_CAUTION:
        case WarningState::RIGHT_CAUTION:
            stats.cautionFrames++;
            break;

        case WarningState::LEFT_DEPARTURE:
        case WarningState::RIGHT_DEPARTURE:
            stats.departureFrames++;
            break;

        case WarningState::LIMITED_VISIBILITY:
            stats.limitedFrames++;
            break;

        case WarningState::NO_LANE:
            stats.noLaneFrames++;
            break;
        }

        if (!hasPrevious || current != previous) {
            if (isCaution(current))
                stats.cautionEvents++;

            if (isDeparture(current))
                stats.departureEvents++;
        }
    }

    // ============================================================
    // 5. Visualization
    // ============================================================

    void drawLane(
        Mat& image,
        const LaneLine& lane,
        const string& label,
        bool confirmed
    ) {
        if (!lane.valid)
            return;

        Scalar color = !lane.observed
            ? Scalar(0, 255, 255)
            : (confirmed ? Scalar(0, 255, 0) : Scalar(0, 165, 255));

        line(
            image,
            lane.bottom,
            lane.top,
            color,
            4,
            LINE_AA
        );

        int x = (int)clamp(
            lane.bottom.x,
            10.0f,
            (float)(W - 160)
        );

        int y = (int)clamp(
            lane.bottom.y - 12.0f,
            175.0f,
            (float)(H - 10)
        );

        putText(
            image,
            label + " " + formatNumber(lane.confidence),
            Point(x, y),
            FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            LINE_AA
        );
    }

    Mat makeDetectedView(
        const Mat& frame,
        const LaneResult& lane,
        const WarningResult& warning,
        const string& videoName,
        int frameNumber,
        double detectMs,
        double warningMs
    ) {
        Mat display;
        resize(frame, display, Size(W, H));

        // --------------------------------------------------------
        // Draw detected lanes
        // --------------------------------------------------------

        const bool confirmed = recognitionConfirmed(lane);
        drawLane(display, lane.left, "L", confirmed);
        drawLane(display, lane.right, "R", confirmed);

        // Vehicle reference point
        circle(
            display,
            Point(W / 2, (int)(H * 0.90f)),
            5,
            Scalar(255, 255, 0),
            FILLED
        );

        // Lane center: only for valid pairs
        if (lane.pairValid &&
            lane.laneCenterX >= 0.0f &&
            lane.laneWidthPx > 0.0f) {

            circle(
                display,
                Point(
                    (int)lane.laneCenterX,
                    (int)(H * 0.95f)
                ),
                6,
                Scalar(255, 0, 0),
                FILLED
            );
        }

        // --------------------------------------------------------
        // Status panel
        // --------------------------------------------------------

        rectangle(display, Rect(0, 0, W, 204),
            Scalar(20, 20, 20), FILLED);

        putText(display,
            videoName + " | Frame " + to_string(frameNumber),
            Point(15, 25), FONT_HERSHEY_SIMPLEX,
            0.62, Scalar(255, 255, 255), 2, LINE_AA);

        putText(display,
            "DETECTION: " + detectionToString(lane),
            Point(15, 53), FONT_HERSHEY_SIMPLEX,
            0.55, Scalar(0, 255, 255), 2, LINE_AA);

        putText(display,
            "VALIDATION: " + validationToString(lane),
            Point(15, 81), FONT_HERSHEY_SIMPLEX,
            0.58, validationColor(lane), 2, LINE_AA);

        putText(display,
            "LANE RECOGNITION: " + recognitionToString(lane),
            Point(15, 109), FONT_HERSHEY_SIMPLEX,
            0.58, recognitionColor(lane), 2, LINE_AA);

        putText(display,
            "WARNING: " + warningToString(warning.state),
            Point(15, 137), FONT_HERSHEY_SIMPLEX,
            0.57, warningColor(warning.state), 2, LINE_AA);

        string clearanceText = "L clearance: " +
            (warning.leftObserved
                ? formatNumber(warning.leftClearancePx, 1) : "N/A");
        clearanceText += " | R clearance: ";
        clearanceText += warning.rightObserved
            ? formatNumber(warning.rightClearancePx, 1) : "N/A";

        putText(display, clearanceText, Point(15, 165),
            FONT_HERSHEY_SIMPLEX, 0.47,
            Scalar(230, 230, 230), 1, LINE_AA);

        string performanceText =
            "Hough: " + to_string(lane.rawHoughCount) +
            " | Filtered: " + to_string(lane.filteredCount) +
            " | Detect: " + formatNumber(detectMs, 1) +
            " ms | Warning: " + formatNumber(warningMs, 2) + " ms";
        putText(display, performanceText, Point(15, 190),
            FONT_HERSHEY_SIMPLEX, 0.44,
            Scalar(220, 220, 220), 1, LINE_AA);

        // Departure warning border
        if (isDeparture(warning.state)) {
            rectangle(
                display,
                Rect(3, 3, W - 6, H - 6),
                Scalar(0, 0, 255),
                5
            );
        }

        return display;
    }

    // ============================================================
    // 6. Comparison Image
    // ============================================================

    Mat makeComparisonImage(
        const Mat& frame,
        const LaneResult& result,
        const Mat& detected,
        const string& reason
    ) {
        Mat original;
        resize(frame, original, Size(W, H));

        Mat edges, roiEdges;

        cvtColor(
            result.edges,
            edges,
            COLOR_GRAY2BGR
        );

        cvtColor(
            result.roiEdges,
            roiEdges,
            COLOR_GRAY2BGR
        );

        Mat info = Mat::zeros(H, W, CV_8UC3);

        vector<string> infoLines = {
            "Raw Hough: " + to_string(result.rawHoughCount),
            "Filtered: " + to_string(result.filteredCount),
            "Left candidates: " + to_string(result.leftClusters),
            "Right candidates: " + to_string(result.rightClusters),
            "Detection: " + detectionToString(result),
            "Validation: " + validationToString(result),
            "Recognition: " + recognitionToString(result),
            "Pair valid: " + to_string((int)result.pairValid),
            "Pair rejected: " + to_string((int)result.pairRejected),
            "Lane width: " + formatNumber(result.laneWidthPx, 1),
            "Lane center: " + formatNumber(result.laneCenterX, 1)
        };

        for (size_t i = 0; i < infoLines.size(); ++i) {
            putText(
                info,
                infoLines[i],
                Point(25, 34 + (int)i * 36),
                FONT_HERSHEY_SIMPLEX,
                0.62,
                Scalar(255, 255, 255),
                2
            );
        }

        putText(
            info,
            "Reason: " + reason.substr(0, 55),
            Point(25, 465),
            FONT_HERSHEY_SIMPLEX,
            0.50,
            Scalar(0, 220, 255),
            1
        );

        // 2 x 3 comparison grid
        Mat top, bottom, grid;

        hconcat(
            vector<Mat>{original, edges, roiEdges},
            top
        );

        hconcat(
            vector<Mat>{info, detected, original},
            bottom
        );

        vconcat(top, bottom, grid);

        Mat reduced;
        resize(grid, reduced, Size(1440, 540));

        return reduced;
    }

    // ============================================================
    // 7. Summary CSV
    // ============================================================

    void writeSummaryHeader(ofstream& out) {
        out
            << "video,width,height,source_fps,frames,"
            << "left_observed_pct,right_observed_pct,"
            << "both_observed_pct,either_observed_pct,"
            << "none_observed_pct,"
            << "left_available_pct,right_available_pct,"
            << "both_available_pct,"
            << "pair_valid_pct,pair_rejected_pct,"
            << "recognition_confirmed_pct,review_required_pct,"
            << "pair_valid_given_both_available_pct,"
            << "both_observed_valid_pct,"
            << "normal_pct,caution_pct,departure_pct,"
            << "limited_pct,no_lane_pct,"
            << "caution_events,departure_events,"
            << "missing_runs,max_missing_frames,"
            << "detect_avg_ms,detect_p95_ms,"
            << "warning_avg_ms,loop_avg_ms,"
            << "detect_fps,wall_fps,"
            << "avg_raw_hough,avg_filtered,"
            << "suspicious_frames,invalid_pair_frames\n";
    }

    void writeSummaryRow(
        ofstream& out,
        const VideoStats& s
    ) {
        double detectFps =
            s.detectTimes.average() > 0.0
            ? 1000.0 / s.detectTimes.average()
            : 0.0;

        double wallFps =
            s.wallSeconds > 0.0
            ? s.frames / s.wallSeconds
            : 0.0;

        out
            << csvEscape(s.name) << ","
            << s.width << ","
            << s.height << ","
            << s.sourceFps << ","
            << s.frames << ","

            << percentage(s.leftObserved, s.frames) << ","
            << percentage(s.rightObserved, s.frames) << ","
            << percentage(s.bothObserved, s.frames) << ","
            << percentage(s.eitherObserved, s.frames) << ","
            << percentage(s.noneObserved, s.frames) << ","

            << percentage(s.leftAvailable, s.frames) << ","
            << percentage(s.rightAvailable, s.frames) << ","
            << percentage(s.bothAvailable, s.frames) << ","

            << percentage(s.pairValidFrames, s.frames) << ","
            << percentage(s.pairRejectedFrames, s.frames) << ","
            << percentage(s.bothObservedValidFrames, s.frames) << ","
            << percentage(s.reviewRequiredFrames, s.frames) << ","

            << percentage(
                s.pairValidFrames,
                s.bothAvailable
            ) << ","

            << percentage(
                s.bothObservedValidFrames,
                s.frames
            ) << ","

            << percentage(s.normalFrames, s.frames) << ","
            << percentage(s.cautionFrames, s.frames) << ","
            << percentage(s.departureFrames, s.frames) << ","
            << percentage(s.limitedFrames, s.frames) << ","
            << percentage(s.noLaneFrames, s.frames) << ","

            << s.cautionEvents << ","
            << s.departureEvents << ","

            << s.missingRuns << ","
            << s.maxMissing << ","

            << s.detectTimes.average() << ","
            << s.detectTimes.percentile(0.95) << ","
            << s.warningTimes.average() << ","
            << s.loopTimes.average() << ","

            << detectFps << ","
            << wallFps << ","

            << (s.frames > 0
                ? (double)s.totalRawHough / s.frames
                : 0.0) << ","

            << (s.frames > 0
                ? (double)s.totalFiltered / s.frames
                : 0.0) << ","

            << s.suspiciousFrames << ","
            << s.pairRejectedFrames
            << "\n";
    }

    // ============================================================
    // 8. Video Analysis
    // ============================================================

    VideoStats analyzeVideo(const string& videoName) {
        VideoStats stats;
        stats.name = videoName;

        fs::path videoPath =
            VIDEO_DIR / videoName;

        fs::path videoOutput =
            OUTPUT_DIR / fs::path(videoName).stem();

        fs::create_directories(videoOutput);
        fs::create_directories(videoOutput / "samples");
        fs::create_directories(videoOutput / "suspicious");

        VideoCapture cap(videoPath.string());

        if (!cap.isOpened()) {
            cerr << "Cannot open video: "
                << videoPath << "\n";
            return stats;
        }

        stats.width =
            (int)cap.get(CAP_PROP_FRAME_WIDTH);

        stats.height =
            (int)cap.get(CAP_PROP_FRAME_HEIGHT);

        stats.sourceFps =
            cap.get(CAP_PROP_FPS);

        if (stats.sourceFps <= 0.0)
            stats.sourceFps = 30.0;

        ofstream framesCsv(
            videoOutput / "frames.csv"
        );

        ofstream eventsCsv(
            videoOutput / "events.csv"
        );

        if (!framesCsv || !eventsCsv) {
            cerr << "Cannot create CSV files.\n";
            return stats;
        }

        // --------------------------------------------------------
        // Frame CSV header
        // --------------------------------------------------------

        framesCsv
            << "frame,time_sec,"
            << "left_observed,right_observed,"
            << "both_observed,either_observed,"
            << "left_available,right_available,"
            << "both_available,"
            << "pair_valid,pair_rejected,"
            << "detection_status,validation_status,recognition_status,"
            << "left_confidence,right_confidence,"
            << "left_bottom_x,right_bottom_x,"
            << "lane_center_x,lane_width_px,"
            << "raw_hough,filtered_candidates,"
            << "left_clusters,right_clusters,"
            << "warning_state,"
            << "left_clearance_px,right_clearance_px,"
            << "detect_ms,warning_ms,loop_ms,"
            << "suspicious\n";

        eventsCsv
            << "frame,time_sec,event,detail\n";

        // --------------------------------------------------------
        // Video writer
        // --------------------------------------------------------

        VideoWriter writer;

        if (SAVE_VIDEO) {
            fs::path outputVideo =
                videoOutput / "detected.mp4";

            writer.open(
                outputVideo.string(),
                VideoWriter::fourcc('m', 'p', '4', 'v'),
                stats.sourceFps,
                Size(W, H),
                true
            );

            if (!writer.isOpened()) {
                cerr << "VideoWriter failed: "
                    << outputVideo << "\n";
            }
        }

        // --------------------------------------------------------
        // Detector / Warning
        // --------------------------------------------------------

        LaneDetector detector;
        LaneWarning warning;

        detector.reset();
        warning.reset();
        warning.setSourceFps(stats.sourceFps);

        WarningState previousWarning =
            WarningState::NO_LANE;

        bool hasPreviousWarning = false;

        bool previousPairValid = false;
        bool hasPreviousPair = false;

        string previousRecognition;
        bool hasPreviousRecognition = false;

        bool previousCenterValid = false;
        float previousCenterX = 0.0f;

        int suspiciousSaved = 0;
        int lastSuspiciousSaved =
            -SUSPICIOUS_GAP_FRAMES;

        int sampleStep = max(
            1,
            (int)round(
                stats.sourceFps * SAMPLE_INTERVAL_SEC
            )
        );

        Mat frame;
        int frameIndex = 0;

        const auto wallStart = Clock::now();

        // ========================================================
        // Main frame loop
        // ========================================================

        while (cap.read(frame)) {
            const auto loopStart = Clock::now();

            // ----------------------------------------------------
            // A. Lane Detection
            // ----------------------------------------------------

            const auto detectStart = Clock::now();

            LaneResult result =
                detector.detect(frame);

            double detectionMs =
                elapsedMs(detectStart);

            stats.detectTimes.add(detectionMs);

            // ----------------------------------------------------
            // B. Warning
            // ----------------------------------------------------

            const auto warningStart = Clock::now();

            WarningResult alert =
                evaluateValidatedWarning(warning, result);

            double warningMs =
                elapsedMs(warningStart);

            stats.warningTimes.add(warningMs);

            double timeSec =
                frameIndex / stats.sourceFps;

            // ----------------------------------------------------
            // C. Detection Statistics
            // ----------------------------------------------------

            bool leftObs =
                result.left.valid &&
                result.left.observed;

            bool rightObs =
                result.right.valid &&
                result.right.observed;

            bool bothObs =
                leftObs && rightObs;

            bool eitherObs =
                leftObs || rightObs;

            bool bothAvail =
                result.left.valid &&
                result.right.valid;

            if (leftObs)
                stats.leftObserved++;

            if (rightObs)
                stats.rightObserved++;

            if (bothObs)
                stats.bothObserved++;

            if (eitherObs)
                stats.eitherObserved++;
            else
                stats.noneObserved++;

            if (result.left.valid)
                stats.leftAvailable++;

            if (result.right.valid)
                stats.rightAvailable++;

            if (bothAvail)
                stats.bothAvailable++;

            // V4 pair validation statistics
            if (result.pairValid)
                stats.pairValidFrames++;

            if (result.pairRejected)
                stats.pairRejectedFrames++;

            if (bothObs && result.pairValid)
                stats.bothObservedValidFrames++;

            if (bothObs && !result.pairValid)
                stats.reviewRequiredFrames++;

            updateMissingRun(
                stats,
                !eitherObs
            );

            stats.totalRawHough +=
                result.rawHoughCount;

            stats.totalFiltered +=
                result.filteredCount;

            // ----------------------------------------------------
            // D. Warning Statistics
            // ----------------------------------------------------

            updateWarningStats(
                stats,
                alert.state,
                previousWarning,
                hasPreviousWarning
            );

            if (!hasPreviousWarning ||
                alert.state != previousWarning) {

                eventsCsv
                    << frameIndex << ","
                    << timeSec << ","
                    << "WARNING_CHANGE,"
                    << csvEscape(
                        warningToString(previousWarning) +
                        " -> " +
                        warningToString(alert.state)
                    )
                    << "\n";
            }

            previousWarning = alert.state;
            hasPreviousWarning = true;

            // ----------------------------------------------------
            // E. Pair Validation Events
            // ----------------------------------------------------

            if (!hasPreviousPair ||
                result.pairValid != previousPairValid) {

                eventsCsv
                    << frameIndex << ","
                    << timeSec << ","
                    << "PAIR_STATUS_CHANGE,"
                    << csvEscape(
                        pairToString(result)
                    )
                    << "\n";
            }

            previousPairValid = result.pairValid;
            hasPreviousPair = true;

            const string recognitionStatus = recognitionToString(result);
            if (!hasPreviousRecognition ||
                recognitionStatus != previousRecognition) {
                eventsCsv << frameIndex << "," << timeSec << ","
                    << "RECOGNITION_CHANGE,"
                    << csvEscape(recognitionStatus) << "\n";
            }
            previousRecognition = recognitionStatus;
            hasPreviousRecognition = true;

            // ----------------------------------------------------
            // F. Suspicious Frame Analysis
            // ----------------------------------------------------

            bool highHough =
                result.rawHoughCount >
                HIGH_HOUGH_COUNT;

            bool validCenter =
                result.pairValid &&
                result.laneCenterX >= 0.0f &&
                result.laneWidthPx > 0.0f;

            bool centerJump = false;

            if (validCenter && previousCenterValid) {
                float difference = abs(
                    result.laneCenterX -
                    previousCenterX
                );

                centerJump =
                    difference >
                    W * CENTER_JUMP_RATIO;
            }

            previousCenterValid = validCenter;

            if (validCenter)
                previousCenterX =
                result.laneCenterX;

            bool invalidPair =
                result.pairRejected;

            bool missingBoth =
                !eitherObs;

            bool suspicious =
                highHough ||
                centerJump ||
                invalidPair ||
                missingBoth ||
                isDeparture(alert.state);

            if (highHough)
                stats.highHoughFrames++;

            if (centerJump)
                stats.centerJumpFrames++;

            if (suspicious)
                stats.suspiciousFrames++;

            string reason;

            if (highHough)
                reason += "HIGH_HOUGH;";

            if (centerJump)
                reason += "CENTER_JUMP;";

            if (invalidPair)
                reason += "INVALID_PAIR;";

            if (missingBoth)
                reason += "NO_OBSERVED_LANE;";

            if (isDeparture(alert.state))
                reason += "DEPARTURE_WARNING;";

            if (suspicious) {
                eventsCsv
                    << frameIndex << ","
                    << timeSec << ","
                    << "SUSPICIOUS,"
                    << csvEscape(reason)
                    << "\n";
            }

            // ----------------------------------------------------
            // G. Visualization
            // ----------------------------------------------------

            Mat detected = makeDetectedView(
                frame,
                result,
                alert,
                videoName,
                frameIndex,
                detectionMs,
                warningMs
            );

            if (writer.isOpened())
                writer.write(detected);

            // ----------------------------------------------------
            // H. Save Sample Images
            // ----------------------------------------------------

            bool saveSample =
                SAVE_IMAGES &&
                frameIndex % sampleStep == 0;

            bool saveSuspicious =
                SAVE_IMAGES &&
                suspicious &&
                suspiciousSaved <
                MAX_SUSPICIOUS_IMAGES &&
                frameIndex - lastSuspiciousSaved >=
                SUSPICIOUS_GAP_FRAMES;

            if (saveSample || saveSuspicious) {
                Mat comparison =
                    makeComparisonImage(
                        frame,
                        result,
                        detected,
                        reason.empty()
                        ? "SAMPLE"
                        : reason
                    );

                string filename =
                    "frame_" +
                    to_string(frameIndex) +
                    ".jpg";

                if (saveSample) {
                    imwrite(
                        (videoOutput /
                            "samples" /
                            filename).string(),
                        comparison
                    );
                }

                if (saveSuspicious) {
                    imwrite(
                        (videoOutput /
                            "suspicious" /
                            filename).string(),
                        comparison
                    );

                    suspiciousSaved++;
                    lastSuspiciousSaved =
                        frameIndex;
                }
            }

            // ----------------------------------------------------
            // I. Display
            // ----------------------------------------------------

            bool exitCurrentVideo = false;

            if (SHOW_WINDOW) {
                imshow(
                    "Lane Analysis V4 Recognition",
                    detected
                );

                int key = waitKey(1);

                if (key == 27) {
                    exitCurrentVideo = true;
                }
            }

            // ----------------------------------------------------
            // J. Frame CSV
            // ----------------------------------------------------

            double loopMs =
                elapsedMs(loopStart);

            stats.loopTimes.add(loopMs);

            framesCsv
                << frameIndex << ","
                << timeSec << ","

                << (leftObs ? 1 : 0) << ","
                << (rightObs ? 1 : 0) << ","
                << (bothObs ? 1 : 0) << ","
                << (eitherObs ? 1 : 0) << ","

                << (result.left.valid ? 1 : 0) << ","
                << (result.right.valid ? 1 : 0) << ","
                << (bothAvail ? 1 : 0) << ","

                // Pair validation
                << (result.pairValid ? 1 : 0) << ","
                << (result.pairRejected ? 1 : 0) << ","
                << csvEscape(detectionToString(result)) << ","
                << csvEscape(validationToString(result)) << ","
                << csvEscape(recognitionToString(result)) << ","

                << result.left.confidence << ","
                << result.right.confidence << ","

                << (result.left.valid
                    ? result.left.bottom.x
                    : -1.0f) << ","

                << (result.right.valid
                    ? result.right.bottom.x
                    : -1.0f) << ","

                << result.laneCenterX << ","
                << result.laneWidthPx << ","

                << result.rawHoughCount << ","
                << result.filteredCount << ","

                << result.leftClusters << ","
                << result.rightClusters << ","

                << csvEscape(
                    warningToString(alert.state)
                ) << ","

                << (alert.leftObserved
                    ? alert.leftClearancePx
                    : -1.0f) << ","

                << (alert.rightObserved
                    ? alert.rightClearancePx
                    : -1.0f) << ","

                << detectionMs << ","
                << warningMs << ","
                << loopMs << ","

                << (suspicious ? 1 : 0)
                << "\n";

            stats.frames++;
            frameIndex++;

            if (frameIndex % 300 == 0) {
                cout
                    << "  " << videoName
                    << " | " << frameIndex
                    << " frames"
                    << " | Detect "
                    << formatNumber(
                        stats.detectTimes.average(),
                        1
                    )
                    << " ms"
                    << " | Pair valid "
                    << formatNumber(
                        percentage(
                            stats.pairValidFrames,
                            stats.frames
                        ),
                        1
                    )
                    << "%"
                    << "\n";
            }

            // ESC: finish this video after writing CSV
            if (exitCurrentVideo) {
                cout << "Skipped: "
                    << videoName << "\n";
                break;
            }
        }

        // ========================================================
        // Video Summary
        // ========================================================

        stats.wallSeconds =
            elapsedMs(wallStart) / 1000.0;

        cap.release();
        writer.release();

        cout << "\n----------------------------------------\n";
        cout << "VIDEO: " << videoName << "\n";
        cout << "----------------------------------------\n";

        cout << "Frames: "
            << stats.frames << "\n";

        cout << "Left observed: "
            << formatNumber(
                percentage(
                    stats.leftObserved,
                    stats.frames
                )
            ) << "%\n";

        cout << "Right observed: "
            << formatNumber(
                percentage(
                    stats.rightObserved,
                    stats.frames
                )
            ) << "%\n";

        cout << "Both observed: "
            << formatNumber(
                percentage(
                    stats.bothObserved,
                    stats.frames
                )
            ) << "%\n";

        cout << "Pair valid: "
            << formatNumber(
                percentage(
                    stats.pairValidFrames,
                    stats.frames
                )
            ) << "%\n";

        cout << "Pair rejected: "
            << formatNumber(
                percentage(
                    stats.pairRejectedFrames,
                    stats.frames
                )
            ) << "%\n";

        cout << "Pair valid among both available: "
            << formatNumber(
                percentage(
                    stats.pairValidFrames,
                    stats.bothAvailable
                )
            ) << "%\n";

        cout << "Review required: "
            << formatNumber(percentage(stats.reviewRequiredFrames, stats.frames))
            << "%\n";

        cout << "Both observed and valid: "
            << formatNumber(
                percentage(
                    stats.bothObservedValidFrames,
                    stats.frames
                )
            ) << "%\n";

        cout << "Caution events: "
            << stats.cautionEvents << "\n";

        cout << "Departure events: "
            << stats.departureEvents << "\n";

        cout << "Detect FPS: "
            << formatNumber(
                stats.detectTimes.average() > 0.0
                ? 1000.0 /
                stats.detectTimes.average()
                : 0.0
            ) << "\n";

        cout << "Wall FPS: "
            << formatNumber(
                stats.wallSeconds > 0.0
                ? stats.frames /
                stats.wallSeconds
                : 0.0
            ) << "\n";

        return stats;
    }

} // namespace

// ============================================================
// 9. Main
// ============================================================

int main() {
    cout << fixed << setprecision(2);

    try {
        fs::create_directories(OUTPUT_DIR);

        ofstream summary(
            OUTPUT_DIR / "summary.csv"
        );

        if (!summary) {
            cerr << "Cannot create summary.csv\n";
            return 1;
        }

        writeSummaryHeader(summary);

        cout
            << "========================================\n"
            << "HOUGH LANE ANALYSIS V4 + PAIR CHECK\n"
            << "Detection + Validation + Recognition + Warning\n"
            << "========================================\n";

        cout << "Input: "
            << VIDEO_DIR << "\n";

        cout << "Output: "
            << OUTPUT_DIR << "\n";

        int completed = 0;

        for (const string& videoName : VIDEO_NAMES) {
            cout << "\nStarting: "
                << videoName << "\n";

            VideoStats stats =
                analyzeVideo(videoName);

            if (stats.frames > 0) {
                writeSummaryRow(
                    summary,
                    stats
                );

                summary.flush();
                completed++;
            }
        }

        destroyAllWindows();

        cout
            << "\n========================================\n"
            << "ANALYSIS COMPLETED\n"
            << "Videos: "
            << completed
            << " / "
            << VIDEO_NAMES.size()
            << "\n"
            << "Summary: "
            << OUTPUT_DIR / "summary.csv"
            << "\n"
            << "========================================\n";

        return completed ==
            (int)VIDEO_NAMES.size()
            ? 0 : 1;
    }
    catch (const exception& e) {
        cerr << "ERROR: "
            << e.what() << "\n";
        return 1;
    }
}
