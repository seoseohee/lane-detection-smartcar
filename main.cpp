// ============================================================
//  main.cpp  —  Project #2 : Automatic Lane Detection For Smart Car
//  메인 / 시연 프로그램
//
//  역할
//   - VideoCapture 로 주행 영상(또는 카메라) 입력
//   - 프레임마다 LaneDetector::detect() → LaneWarning::evaluate() 호출
//   - 차선·차로 영역·경고 상태·검증 실패 원인·실제 처리 FPS 를 화면에 표시
//   - VideoWriter 로 결과 영상 저장, 프레임별 CSV 로그, 종료 시 요약 출력
//
//  빌드 (Linux)   : g++ -O2 -std=c++17 main.cpp lane_detector.cpp lane_warning.cpp -o lane_demo `pkg-config --cflags --libs opencv4`
//  빌드 (VS2022)  : 세 .cpp 를 같은 프로젝트에 넣고 OpenCV include/lib 설정 후 빌드
//  실행           : lane_demo <video.mp4 | camera_index> [--out demo.mp4] [--csv log.csv] [--no-show] [--debug]
// ============================================================

#include <opencv2/opencv.hpp>

#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "lane_detector.h"
#include "lane_warning.h"

#ifdef _WIN32
#include <windows.h>   // Beep()
#endif

using namespace cv;
using namespace std;

namespace {

    constexpr int W = LaneDetector::WIDTH;    // 표시/분석 해상도 960x540
    constexpr int H = LaneDetector::HEIGHT;

    // ---------- 문자열 / 색상 ----------
    string recognitionText(const LaneResult& r) {
        switch (r.recognition) {
        case Recognition::CONFIRMED:       return "CONFIRMED";
        case Recognition::REVIEW_REQUIRED: return "REVIEW REQUIRED";
        case Recognition::PARTIAL:         return "PARTIAL DETECTION";
        default:                           return "NOT DETECTED";
        }
    }
    string detectionText(const LaneResult& r) {
        bool l = r.left.observed, rr = r.right.observed;
        if (l && rr) return "BOTH CANDIDATES FOUND";
        if (l) return "LEFT CANDIDATE ONLY";
        if (rr) return "RIGHT CANDIDATE ONLY";
        if (r.left.usable || r.right.usable) return "TRACKING (recent)";
        return "NO CANDIDATES";
    }
    bool isDeparture(WarningState s) { return s == WarningState::LEFT_DEPARTURE || s == WarningState::RIGHT_DEPARTURE; }
    bool isLaneChange(WarningState s) { return s == WarningState::LEFT_LANE_CHANGE || s == WarningState::RIGHT_LANE_CHANGE; }
    bool isCaution(WarningState s) { return s == WarningState::LEFT_CAUTION || s == WarningState::RIGHT_CAUTION; }

    // 청각 경보: 이탈 상태에 '진입'하는 순간 1회. Windows 는 Beep(), 그 외 플랫폼은 터미널 벨(\a).
    void soundAlert() {
#ifdef _WIN32
        Beep(1000, 150);
#else
        fputc('\a', stdout); fflush(stdout);
#endif
    }

    Scalar warningColor(WarningState s) {
        if (isDeparture(s)) return Scalar(0, 0, 255);
        if (isCaution(s))   return Scalar(0, 200, 255);
        if (isLaneChange(s)) return Scalar(255, 160, 0);
        if (s == WarningState::NORMAL) return Scalar(0, 220, 0);
        return Scalar(160, 160, 160);
    }

    // ---------- 화면 구성 ----------
    Mat render(const Mat& frame, const LaneResult& r, const WarningResult& w,
               double procMs, double procFps, double srcFps, long frameIdx, bool debug) {
        Mat d;
        resize(frame, d, Size(W, H));
        if (d.channels() == 1) cvtColor(d, d, COLOR_GRAY2BGR);
        else if (d.channels() == 4) cvtColor(d, d, COLOR_BGRA2BGR);

        const bool confirmed = r.recognition == Recognition::CONFIRMED;

        // 차로 영역 채우기 (확정된 경우만)
        if (confirmed) {
            Mat layer = d.clone();
            vector<Point> poly = { r.left.bottom, r.left.top, r.right.top, r.right.bottom };
            Scalar fill = isDeparture(w.state) ? Scalar(0, 0, 255) : isCaution(w.state) ? Scalar(0, 200, 255)
                        : isLaneChange(w.state) ? Scalar(255, 160, 0) : Scalar(0, 200, 0);
            fillConvexPoly(layer, poly, fill);
            addWeighted(layer, 0.22, d, 0.78, 0, d);
        }
        // 차선 : 녹색=확정, 주황=검증 실패(REVIEW), 노랑=최근 관측 없이 추적 중
        auto drawLane = [&](const LaneLine& L, const string& tag) {
            if (!L.valid) return;
            Scalar c = !L.observed ? Scalar(0, 255, 255) : confirmed ? Scalar(0, 255, 0) : Scalar(0, 165, 255);
            line(d, L.bottom, L.top, c, 5, LINE_AA);
            char buf[64]; snprintf(buf, sizeof(buf), "%s conf %.2f col %.2f", tag.c_str(), L.confidence, L.colorRatio);
            int x = (int)max(10.0f, min((float)W - 230, L.bottom.x - 40));
            putText(d, buf, Point(x, H - 40), FONT_HERSHEY_SIMPLEX, 0.45, c, 1, LINE_AA);
        };
        drawLane(r.left, "L"); drawLane(r.right, "R");

        // 차량 기준점(노랑) / 차로 중심(파랑)
        int evalY = (int)(H * 0.90f);
        line(d, Point(W / 2, evalY - 18), Point(W / 2, evalY + 18), Scalar(0, 255, 255), 3);
        if (confirmed) {
            int cx = (int)r.laneCenterX;
            line(d, Point(cx, evalY - 12), Point(cx, evalY + 12), Scalar(255, 120, 0), 3);
        }

        // ---------- 상단 패널 ----------
        rectangle(d, Rect(0, 0, W, 118), Scalar(20, 20, 20), FILLED);
        Scalar recCol = confirmed ? Scalar(0, 255, 0) : r.recognition == Recognition::REVIEW_REQUIRED ? Scalar(0, 165, 255) : Scalar(0, 220, 255);
        putText(d, "DETECTION : " + detectionText(r), Point(12, 22), FONT_HERSHEY_SIMPLEX, 0.52, Scalar(0, 255, 255), 1, LINE_AA);
        putText(d, "VALIDATION: " + r.validationReason, Point(12, 46), FONT_HERSHEY_SIMPLEX, 0.52,
                r.validationFlags == VAL_OK ? Scalar(0, 255, 0) : (r.validationFlags & VAL_NOT_BOTH) ? Scalar(170, 170, 170) : Scalar(0, 0, 255), 1, LINE_AA);
        putText(d, "RECOGNITION: " + recognitionText(r), Point(12, 70), FONT_HERSHEY_SIMPLEX, 0.52, recCol, 1, LINE_AA);

        // 경고 (크게)
        string wtext = string("WARNING: ") + LaneWarning::toString(w.state);
        if (w.heldFrames > 0) wtext += " (held)";
        putText(d, wtext, Point(12, 102), FONT_HERSHEY_SIMPLEX, 0.75, warningColor(w.state), 2, LINE_AA);

        // 우측: FPS / 편차 / 폭
        char buf[128];
        snprintf(buf, sizeof(buf), "proc %.1f ms  (%.0f FPS)", procMs, procFps);
        putText(d, buf, Point(W - 290, 22), FONT_HERSHEY_SIMPLEX, 0.55, Scalar(255, 255, 255), 1, LINE_AA);
        snprintf(buf, sizeof(buf), "source %.0f FPS  frame %ld", srcFps, frameIdx);
        putText(d, buf, Point(W - 290, 46), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(200, 200, 200), 1, LINE_AA);
        snprintf(buf, sizeof(buf), "offset %+.2f  v %+.4f  cam %+.2f%s", w.offsetRatio, w.lateralVelocity, w.cameraOffsetRatio, w.cameraCalibrated ? "" : "*");
        putText(d, buf, Point(W - 290, 70), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(200, 200, 200), 1, LINE_AA);
        snprintf(buf, sizeof(buf), "width %.0f px (prior %.0f)  hough %d", r.laneWidthPx, r.expectedLaneWidthPx, r.rawHoughCount);
        putText(d, buf, Point(W - 290, 94), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(200, 200, 200), 1, LINE_AA);

        // 편차 바 (하단 중앙): 차로 안에서 차량 위치
        {
            int bx = W / 2 - 150, by = H - 22, bw = 300, bh = 10;
            rectangle(d, Rect(bx, by, bw, bh), Scalar(90, 90, 90), FILLED);
            // 주의/이탈 구간 표시
            int c1 = (int)(bw * 0.12f), c2 = (int)(bw * 0.22f);
            rectangle(d, Rect(bx + bw / 2 - c2, by, c2 - c1, bh), Scalar(0, 200, 255), FILLED);
            rectangle(d, Rect(bx + bw / 2 + c1, by, c2 - c1, bh), Scalar(0, 200, 255), FILLED);
            rectangle(d, Rect(bx, by, bw / 2 - c2, bh), Scalar(0, 0, 255), FILLED);
            rectangle(d, Rect(bx + bw / 2 + c2, by, bw / 2 - c2, bh), Scalar(0, 0, 255), FILLED);
            if (w.basedOnConfirmedLane || (w.leftObserved != w.rightObserved)) {
                float o = max(-0.5f, min(0.5f, w.offsetRatio));
                int px = bx + bw / 2 + (int)(o * bw);
                rectangle(d, Rect(px - 4, by - 4, 8, bh + 8), Scalar(255, 255, 255), FILLED);
            }
        }

        // 이탈: 빨간 테두리 깜빡임 + 큰 문구
        if (isDeparture(w.state) && (frameIdx / 4) % 2 == 0) {
            rectangle(d, Rect(0, 0, W, H), Scalar(0, 0, 255), 12);
            string big = w.state == WarningState::LEFT_DEPARTURE ? "<<  LANE DEPARTURE" : "LANE DEPARTURE  >>";
            int base = 0; Size ts = getTextSize(big, FONT_HERSHEY_DUPLEX, 1.3, 3, &base);
            putText(d, big, Point((W - ts.width) / 2, H / 2 + 60), FONT_HERSHEY_DUPLEX, 1.3, Scalar(0, 0, 255), 3, LINE_AA);
        } else if (isLaneChange(w.state)) {
            string big = "LANE CHANGE (intent estimated) - no alarm";
            int base = 0; Size ts = getTextSize(big, FONT_HERSHEY_SIMPLEX, 0.8, 2, &base);
            putText(d, big, Point((W - ts.width) / 2, H / 2 + 60), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 160, 0), 2, LINE_AA);
        }

        if (debug) {
            // 디버그: ROI 에지 + 색상 마스크 작은 창
            Mat e, m; cvtColor(r.roiEdges, e, COLOR_GRAY2BGR); cvtColor(r.colorMask, m, COLOR_GRAY2BGR);
            resize(e, e, Size(W / 4, H / 4)); resize(m, m, Size(W / 4, H / 4));
            e.copyTo(d(Rect(W - W / 4 - 8, 126, W / 4, H / 4)));
            m.copyTo(d(Rect(W - W / 4 - 8, 126 + H / 4 + 6, W / 4, H / 4)));
            putText(d, "ROI edges", Point(W - W / 4 - 4, 140), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(255, 255, 255), 1);
            putText(d, "color mask", Point(W - W / 4 - 4, 146 + H / 4 + 8), FONT_HERSHEY_SIMPLEX, 0.4, Scalar(255, 255, 255), 1);
        }
        return d;
    }

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <video | camera_index> [--out out.mp4] [--csv log.csv] [--no-show] [--debug] [--no-sound]\n";
        return 1;
    }
    string src = argv[1], outPath, csvPath;
    bool show = true, debug = false, sound = true;
    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--no-show") show = false;
        else if (a == "--debug") debug = true;
        else if (a == "--no-sound") sound = false;
        else if (a.rfind("--", 0) == 0) { cerr << "[ERROR] unknown option: " << a << "\n"; return 1; }
        else outPath = a;                      // 두 번째 위치 인자 = 출력 영상 경로
    }

    try {
        VideoCapture cap;
        if (src.size() <= 2 && isdigit((unsigned char)src[0])) cap.open(stoi(src));
        else cap.open(src);
        if (!cap.isOpened()) { cerr << "[ERROR] cannot open input: " << src << "\n"; return 1; }

        double srcFps = cap.get(CAP_PROP_FPS);
        if (!(srcFps > 1.0) || srcFps > 240.0) srcFps = 30.0;
        int inW = (int)cap.get(CAP_PROP_FRAME_WIDTH), inH = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
        cout << "Input: " << src << "  " << inW << "x" << inH << " @ " << srcFps << " fps  (analysis " << W << "x" << H << ")\n";

        VideoWriter writer;
        if (!outPath.empty()) {
            writer.open(outPath, VideoWriter::fourcc('m', 'p', '4', 'v'), srcFps, Size(W, H), true);
            if (!writer.isOpened()) cerr << "[WARN] cannot open writer: " << outPath << " (continuing without saving)\n";
        }
        ofstream csv;
        if (!csvPath.empty()) {
            csv.open(csvPath);
            csv << "frame,time_sec,detection,validation,recognition,warning,left_x,right_x,lane_width,offset_ratio,lateral_v,"
                   "left_conf,right_conf,left_color,right_color,raw_hough,proc_ms\n";
        }

        LaneDetector detector; LaneWarning warning;
        detector.reset(); warning.reset();
        warning.setSourceFps(srcFps);          // 시간 기반 임계값을 이 영상의 FPS 로 환산

        deque<double> recent;            // 이동 평균 FPS (최근 30 프레임)
        double totalMs = 0; long n = 0;
        map<string, long> recCount, reasonCount, warnCount;
        long warnEvents = 0; WarningState prevW = WarningState::NO_LANE;

        Mat frame;
        auto wallStart = chrono::steady_clock::now();
        while (cap.read(frame)) {
            if (frame.empty()) break;
            auto t0 = chrono::steady_clock::now();
            LaneResult r = detector.detect(frame);          // 1) 차선 검출 + 검증
            WarningResult w = warning.evaluate(r);          // 2) 이탈 위험 판단
            double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();   // 알고리즘 처리 시간만 측정

            totalMs += ms; ++n;
            recent.push_back(ms); if (recent.size() > 30) recent.pop_front();
            double avg = 0; for (double v : recent) avg += v; avg /= recent.size();

            recCount[recognitionText(r)]++; reasonCount[r.validationReason]++;
            string ws = LaneWarning::toString(w.state); warnCount[ws]++;
            if (w.state != prevW && (isDeparture(w.state) || isCaution(w.state) || isLaneChange(w.state))) warnEvents++;
            if (sound && show && w.state != prevW && isDeparture(w.state)) soundAlert();   // 이탈 진입 시 1회 경보음
            prevW = w.state;

            Mat view = render(frame, r, w, avg, 1000.0 / max(avg, 1e-3), srcFps, n - 1, debug);
            if (writer.isOpened()) writer.write(view);
            if (csv.is_open())
                csv << n - 1 << "," << (n - 1) / srcFps << "," << detectionText(r) << "," << r.validationReason << "," << recognitionText(r) << ","
                    << ws << "," << (r.left.valid ? r.left.bottom.x : -1) << "," << (r.right.valid ? r.right.bottom.x : -1) << ","
                    << r.laneWidthPx << "," << w.offsetRatio << "," << w.lateralVelocity << "," << r.left.confidence << "," << r.right.confidence << ","
                    << r.left.colorRatio << "," << r.right.colorRatio << "," << r.rawHoughCount << "," << ms << "\n";
            if (show) {
                imshow("Lane Detection - Smart Car", view);
                int k = waitKey(1);
                if (k == 27 || k == 'q') break;
                if (k == 'd') debug = !debug;
            }
        }
        double wallSec = chrono::duration<double>(chrono::steady_clock::now() - wallStart).count();

        if (n == 0) { cerr << "[ERROR] no frames read\n"; return 1; }
        cout << "\n===== SUMMARY =====\n";
        cout << "frames: " << n << "   avg processing: " << totalMs / n << " ms  -> " << 1000.0 * n / totalMs << " FPS (algorithm only)\n";
        cout << "wall-clock FPS incl. drawing/encoding: " << n / wallSec << "\n";
        cout << "recognition:"; for (auto& kv : recCount) cout << "  " << kv.first << "=" << 100.0 * kv.second / n << "%"; cout << "\n";
        cout << "validation :"; for (auto& kv : reasonCount) cout << "  " << kv.first << "=" << kv.second; cout << "\n";
        cout << "warning    :"; for (auto& kv : warnCount) cout << "  " << kv.first << "=" << kv.second; cout << "\n";
        cout << "warning events (state changes into caution/departure/lane-change): " << warnEvents << "\n";
        if (writer.isOpened()) cout << "saved: " << outPath << "\n";
        if (show) destroyAllWindows();
        return 0;
    } catch (const exception& e) {
        cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }
}
