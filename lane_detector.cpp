// ============================================================
//  lane_detector.cpp  (V5)
//  Hough Transform 기반 차선 후보 검출 + 검증 + 추적
// ============================================================

#include "lane_detector.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cv;
using namespace std;

namespace {

    constexpr int W = LaneDetector::WIDTH;
    constexpr int H = LaneDetector::HEIGHT;

    // ROI 상단은 고정값이 아니라 지평선(소실점) 추정치를 따라간다.
    //   detect() 시작 시 horizonY_ 로부터 topY 를 계산해 아래 함수들에 인자로 넘긴다 (검출기 인스턴스별로 독립).
    //   (영상마다 카메라 피치가 달라 지평선이 0.48H~0.60H 사이에서 움직이며, 고정 0.52H 를 쓰면
    //    지평선이 더 낮은 영상에서 진짜 차선 쌍이 ROI 안에서 X자로 교차해 기하 검증에 탈락한다)
    constexpr float TOP_Y_DEFAULT = 0.52f * H;
    constexpr float TOP_Y_MIN     = 0.44f * H;
    constexpr float TOP_Y_MAX     = 0.66f * H;
    constexpr float TOP_Y_MARGIN  = 0.015f * H;  // ROI 상단 = 지평선 + 여유
    constexpr float BOTTOM_Y = 0.95f * H;

    // 차선 쌍 폭 검사 구간 (V4 유지)
    constexpr float PAIR_CHECK_TOP    = 0.75f * H;
    constexpr float PAIR_CHECK_MID    = 0.85f * H;
    constexpr float PAIR_CHECK_BOTTOM = 0.95f * H;

    // ---- 색상 검증 ----
    // 점선은 선 길이의 30~50%만 칠해져 있으므로, 전체 구간 기준 비율 임계값은 낮게 둔다.
    constexpr float MIN_COLOR_RATIO     = 0.12f;
    constexpr float MIN_COLOR_RATIO_WEAK = 0.04f;  // 폭 prior 가 강하게 맞을 때 반대쪽에 허용하는 최소 색상 비율
    constexpr float COLOR_SKIP_TOP      = 0.22f;   // 색상 검사에서 제외할 ROI 상단 비율
    constexpr float COLOR_EMA_ALPHA     = 0.15f;   // 추적선 색상 비율 EMA (점선 위상 변화 평활)
    constexpr int   COLOR_SAMPLES       = 40;
    constexpr int   LOCAL_CONTRAST_WIN  = 41;    // 주변 대비 계산 박스 크기 (px)
    constexpr int   LOCAL_CONTRAST_MIN  = 15;    // gray - localMean >= 15 이면 "주변보다 밝음" (해질녘 영상 기준)

    // ---- 기하 검증 ----
    constexpr float MIN_WIDTH_BOTTOM = 0.15f * W;
    constexpr float MAX_WIDTH_BOTTOM = 0.95f * W;
    constexpr float MIN_CONVERGENCE  = 0.90f;    // width(ROI 상단) <= 0.90 * width(BOTTOM_Y)  (원근 수렴)
    constexpr float VP_Y_MIN = 0.10f * H;        // 소실점 y 허용 범위 (지평선은 이 안에 있어야 함)
    constexpr float VP_Y_MAX = 0.68f * H;
    constexpr float HORIZON_EMA_ALPHA = 0.08f;   // 확정 쌍의 소실점으로 지평선 추정치를 천천히 갱신
    constexpr float WIDTH_PRIOR_TOL = 0.25f;     // 확정 폭 EMA 대비 ±25% 허용
    constexpr float MIN_LANE_SLOPE  = 0.12f;     // |dx/dy| 최소값: 거의 수직인 선(차량 모서리)은 차선이 아님
    constexpr float VP_X_MIN = 0.15f * W;        // 소실점 x 허용 범위
    constexpr float VP_X_MAX = 0.85f * W;

    // ---- 신뢰도 ----
    constexpr float MIN_CONFIDENCE = 0.30f;      // V4: 0.35

    // ---- 추적 ----
    constexpr float EMA_ALPHA      = 0.40f;
    constexpr int   MAX_MISSED     = 12;         // V4: 4  (점선 간격 대응)
    constexpr int   RECENT_FRAMES  = 6;          // usable 판정
    constexpr int   HOLD_FRAMES    = 8;          // 색상만 실패 시 확정 유지 허용 프레임
    constexpr float WIDTH_EMA_ALPHA = 0.05f;

    struct Segment {
        Vec4i line;
        float a, b;
        float bottomX;
        float length;
        float colorScore;
    };

    struct Candidate {
        LaneLine lane;
        float a = 0, b = 0;
    };

    float getX(float a, float b, float y) { return a * y + b; }
    float clamp01(float x) { return max(0.0f, min(1.0f, x)); }

    bool getParams(const LaneLine& lane, float& a, float& b) {
        if (!lane.valid) return false;
        float dy = lane.bottom.y - lane.top.y;
        if (fabs(dy) < 1e-4f) return false;
        a = (lane.bottom.x - lane.top.x) / dy;
        b = lane.bottom.x - a * lane.bottom.y;
        return true;
    }

    // ============================================================
    // 1. 색상 마스크 : 절대 HSV 조건  OR  주변 대비(적응형) 조건
    // ============================================================
    Mat makeColorMask(const Mat& bgr, const Mat& gray) {
        Mat hsv;
        cvtColor(bgr, hsv, COLOR_BGR2HSV);
        vector<Mat> ch; split(hsv, ch);
        const Mat& S = ch[1];

        // (a) 절대 조건 - 밝은 흰색
        Mat whiteAbs;
        // 역광으로 노면 전체가 밝아지면 낮은 절대 임계값은 노면을 통째로 잡는다 → 충분히 밝고 채도 낮은 것만
        inRange(hsv, Scalar(0, 0, 190), Scalar(179, 60, 255), whiteAbs);

        // (b) 적응형 조건 - 주변(41x41 박스)보다 LOCAL_CONTRAST_MIN 이상 밝고 채도가 낮음
        //     어두운 영상·그림자·터널에서 절대 임계값이 실패하는 경우를 보완
        Mat localMean, diff, brighter, lowSat, whiteAdaptive;
        blur(gray, localMean, Size(LOCAL_CONTRAST_WIN, LOCAL_CONTRAST_WIN));
        subtract(gray, localMean, diff, noArray(), CV_16S);
        brighter = diff > LOCAL_CONTRAST_MIN;
        lowSat = S < 95;
        bitwise_and(brighter, lowSat, whiteAdaptive);

        // (c) 노란색 차선 (V4보다 V 하한을 낮춤: 어두운 영상 대응)
        Mat yellow;
        inRange(hsv, Scalar(12, 55, 55), Scalar(40, 255, 255), yellow);

        // (d) 파란색·하늘색 차선 (버스전용차로 청색 실선/점선 포함; OpenCV hue 기준 파랑 ≈ 120)
        Mat blue;
        inRange(hsv, Scalar(85, 60, 60), Scalar(130, 255, 255), blue);

        Mat mask = whiteAbs | whiteAdaptive | yellow | blue;
        morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_RECT, Size(3, 3)));
        return mask;
    }

    // ============================================================
    // 2. 선 전체 구간 색상 비율
    //    - ROI 상단(topY)~BOTTOM_Y 전 구간을 COLOR_SAMPLES 점으로 나누고
    //    - 각 y 에서 좌우 ±halfWin 윈도우 안에 마스크 픽셀이 하나라도 있으면 매칭
    //    - 윈도우 폭은 원근에 따라 아래로 갈수록 넓게 (상단 3px → 하단 9px)
    // ============================================================
    float lineColorRatio(float a, float b, const Mat& colorMask, float topY) {
        int matched = 0, total = 0;
        // 지평선 근처(상단 22%)는 모든 직선이 소실점으로 모여 색상 증거가 서로 섞이므로 제외
        const float y0 = topY + COLOR_SKIP_TOP * (BOTTOM_Y - topY);
        for (int i = 0; i < COLOR_SAMPLES; ++i) {
            float t = (float)i / (COLOR_SAMPLES - 1);
            float y = y0 + (BOTTOM_Y - y0) * t;
            int py = cvRound(y);
            int x = cvRound(getX(a, b, y));
            int halfWin = 2 + cvRound(6.0f * t);
            if (py < 0 || py >= colorMask.rows) continue;
            int x0 = max(0, x - halfWin), x1 = min(colorMask.cols - 1, x + halfWin);
            if (x1 < x0) continue;
            total++;
            const uchar* row = colorMask.ptr<uchar>(py);
            for (int xx = x0; xx <= x1; ++xx) {
                if (row[xx]) { matched++; break; }
            }
        }
        return total > 0 ? (float)matched / total : 0.0f;
    }

    // ============================================================
    // 3. 기하 검증 (색상/신뢰도 제외) - 실패 시 플래그 반환
    // ============================================================
    struct PairGeometry {
        float widthBottom = 0, widthTop = 0, widthRoiTop = 0, vpY = -1;
        bool ok = false;
    };

    PairGeometry checkGeometry(float la, float lb, float ra, float rb, float expectedWidth, float topY) {
        PairGeometry g;
        auto widthAt = [&](float y) { return getX(ra, rb, y) - getX(la, lb, y); };

        float wTop = widthAt(PAIR_CHECK_TOP);
        float wMid = widthAt(PAIR_CHECK_MID);
        float wBot = widthAt(PAIR_CHECK_BOTTOM);
        g.widthBottom = wBot; g.widthTop = wTop;

        if (!std::isfinite(wTop) || !std::isfinite(wMid) || !std::isfinite(wBot)) return g;

        // (1) 좌우 순서: 폭 검사 구간(75~95 %)에서는 반드시 좌 < 우
        if (wTop <= 0 || wMid <= 0 || wBot <= 0) return g;

        // (2) 하단 차로 폭 범위
        if (wBot < MIN_WIDTH_BOTTOM || wBot > MAX_WIDTH_BOTTOM) return g;

        // (3) 기울기 방향: 좌측 차선은 '/' (dx/dy<0), 우측 차선은 '\\' (dx/dy>0) 이어야 하고
        //     거의 수직인 선(차량 모서리, 기둥)은 제외
        if (la > -MIN_LANE_SLOPE || ra < MIN_LANE_SLOPE) return g;

        // (4) 소실점 : 두 직선의 교점. 지평선 범위 안, 화면 가로 범위 안, 그리고 폭 검사 구간보다 위에 있어야 함
        //     (교점이 75 % 아래로 내려오면 ROI 안에서 X자로 교차하는 잘못된 쌍)
        //     x = la*y+lb = ra*y+rb  ->  y = (rb-lb)/(la-ra)
        if (fabs(la - ra) < 1e-5f) return g;   // 완전 평행 (차량 윤곽선 쌍)
        g.vpY = (rb - lb) / (la - ra);
        float vpX = la * g.vpY + lb;
        if (g.vpY < VP_Y_MIN || g.vpY > VP_Y_MAX) return g;
        if (g.vpY > PAIR_CHECK_TOP - 0.05f * H) return g;
        if (vpX < VP_X_MIN || vpX > VP_X_MAX) return g;

        // (5) 원근 수렴: 소실점 바로 아래(또는 ROI 상단)에서의 폭이 하단 폭보다 충분히 좁아야 함
        float yc = max(topY, g.vpY + 0.05f * H);
        float wRoi = widthAt(yc);
        g.widthRoiTop = wRoi;
        if (wTop > wBot * 1.05f || wMid > wBot * 1.05f) return g;
        if (wRoi > wBot * MIN_CONVERGENCE) return g;

        // (6) 확정 이력이 있으면 폭 prior 적용 (도로 경계: 너무 넓음 / 차량 윤곽: 너무 좁음)
        if (expectedWidth > 0) {
            float r = wBot / expectedWidth;
            if (r < 1.0f - WIDTH_PRIOR_TOL || r > 1.0f + WIDTH_PRIOR_TOL) return g;
        }
        g.ok = true;
        return g;
    }

    // ============================================================
    // 4. Hough 선분의 색상 일치도 (V4 유지)
    // ============================================================
    float evaluateColor(const Mat& colorMask, const Vec4i& s) {
        int matched = 0, total = 0;
        for (int i = 0; i <= 12; ++i) {
            float t = i / 12.0f;
            int x = cvRound(s[0] + (s[2] - s[0]) * t);
            int y = cvRound(s[1] + (s[3] - s[1]) * t);
            for (int oy = -2; oy <= 2; oy += 2)
                for (int ox = -2; ox <= 2; ox += 2) {
                    int px = x + ox, py = y + oy;
                    if (px < 0 || px >= colorMask.cols || py < 0 || py >= colorMask.rows) continue;
                    total++;
                    if (colorMask.at<uchar>(py, px) > 0) matched++;
                }
        }
        return total > 0 ? (float)matched / total : 0.0f;
    }

    // ------------------------------------------------------------
    // 가중 최소제곱 직선 피팅 x = a*y + b  (Huber 가중치 재추정 2회)
    // ------------------------------------------------------------
    bool fitLineXofY(const vector<Point2f>& pts, float& a, float& b, float topY) {
        if (pts.size() < 2) return false;
        // 초기 가중치: 화면 아래쪽(가까운) 점일수록 크게. 멀리 있는 점선 토막은 짧고 위치 오차가 커서,
        // 균등 가중이면 가까운 토막이 비는 순간 직선이 멀리 쪽으로 끌려가 하단 x 가 수십 px 어긋난다.
        vector<double> w(pts.size(), 1.0);
        vector<double> w0(pts.size(), 1.0);
        for (size_t i = 0; i < pts.size(); ++i) {
            double t = (pts[i].y - topY) / max(1.0f, BOTTOM_Y - topY);
            t = max(0.0, min(1.0, t));
            w0[i] = 0.4 + 1.6 * t;
            w[i] = w0[i];
        }
        const double huberK = 10.0;   // px: 이보다 큰 잔차는 영향 축소
        for (int it = 0; it < 3; ++it) {
            double sw = 0, sx = 0, sy = 0, syy = 0, sxy = 0;
            for (size_t i = 0; i < pts.size(); ++i) {
                double x = pts[i].x, y = pts[i].y, wi = w[i];
                sw += wi; sx += wi * x; sy += wi * y; syy += wi * y * y; sxy += wi * x * y;
            }
            double den = sw * syy - sy * sy;
            if (fabs(den) < 1e-6) return false;
            a = (float)((sw * sxy - sx * sy) / den);
            b = (float)((sx - a * sy) / sw);
            if (it < 2) {
                for (size_t i = 0; i < pts.size(); ++i) {
                    double r = fabs(pts[i].x - (a * pts[i].y + b));
                    w[i] = w0[i] * (r <= huberK ? 1.0 : huberK / r);
                }
            }
        }
        return std::isfinite(a) && std::isfinite(b);
    }

    // ============================================================
    // 5. 선분 군집 -> 차선 후보 (V4 유지, colorRatio 추가)
    // ============================================================
    Candidate makeLane(const vector<Segment>& segments, const vector<int>& indices, const Mat& colorMask, float topY) {
        Candidate c;
        if (indices.empty()) return c;

        vector<Point2f> points;
        float totalLength = 0, weightedColor = 0;
        for (int idx : indices) {
            const Segment& s = segments[idx];
            points.emplace_back((float)s.line[0], (float)s.line[1]);
            points.emplace_back((float)s.line[2], (float)s.line[3]);
            totalLength += s.length;
            weightedColor += s.colorScore * s.length;
        }
        if (points.size() < 2) return c;

        // 직선 x = a*y + b 를 Huber 가중 최소제곱(IRLS)으로 피팅
        // (cv::fitLine 은 OpenCV 5 에서 모듈이 바뀌어 직접 구현 — 4.x / 5.x 동일 동작)
        float a = 0, b = 0;
        if (!fitLineXofY(points, a, b, topY)) return c;
        if (fabs(a) > 12.0f) return c;      // 거의 수평인 직선 제외 (V4: |dir.y| < 0.08)
        float topX = getX(a, b, topY), bottomX = getX(a, b, BOTTOM_Y);
        if (topX < -0.2f * W || topX > 1.2f * W || bottomX < -0.1f * W || bottomX > 1.1f * W) return c;

        float error = 0;
        for (const auto& p : points) error += fabs(p.x - getX(a, b, p.y));
        error /= (float)points.size();
        if (error > 28.0f) return c;

        float segColor = weightedColor / max(1.0f, totalLength);
        float supportScore = clamp01(totalLength / 220.0f);
        float fitScore = clamp01(1.0f - error / 28.0f);

        LaneLine& lane = c.lane;
        lane.valid = true; lane.observed = true; lane.usable = true; lane.missed = 0;
        lane.top = Point2f(topX, topY);
        lane.bottom = Point2f(bottomX, BOTTOM_Y);
        // 선 전체 구간 색상 비율 (검증에 사용) - 선분 색상 점수와 max 결합
        lane.colorRatio = max(lineColorRatio(a, b, colorMask, topY), 0.9f * segColor);
        lane.confidence = 0.35f * supportScore + 0.35f * fitScore + 0.30f * max(segColor, lane.colorRatio);
        c.a = a; c.b = b;
        return c;
    }

    // ============================================================
    // 6. 후보 군집화 (V4 유지)
    // ============================================================
    vector<Candidate> buildCandidates(const vector<Segment>& segments, const Mat& colorMask, float topY) {
        vector<Candidate> result;
        vector<bool> used(segments.size(), false);
        for (int i = 0; i < (int)segments.size(); ++i) {
            if (used[i]) continue;
            vector<int> group{ i };
            used[i] = true;
            float center = segments[i].bottomX, sumWeight = segments[i].length;
            for (int j = i + 1; j < (int)segments.size(); ++j) {
                if (used[j]) continue;
                if (fabs(segments[j].bottomX - center) > 55.0f) continue;
                if (fabs(segments[j].a - segments[i].a) > 0.55f) continue;
                used[j] = true; group.push_back(j);
                float w = segments[j].length;
                center = (center * sumWeight + segments[j].bottomX * w) / (sumWeight + w);
                sumWeight += w;
            }
            Candidate c = makeLane(segments, group, colorMask, topY);
            if (c.lane.valid) result.push_back(c);
        }
        return result;
    }

    // ============================================================
    // 7-a. 단일 차선 점수 (V4 chooseLane 과 동일한 기준)
    // ============================================================
    float singleScore(const Candidate& c, bool left, bool trackValid, float previousX) {
        const float target = left ? W * 0.25f : W * 0.75f;
        float x = c.lane.bottom.x;
        float positionScore = clamp01(1.0f - fabs(x - target) / (W * 0.45f));
        float score = 0.65f * c.lane.confidence + 0.35f * positionScore;
        if (trackValid) {
            float temporal = clamp01(1.0f - fabs(x - previousX) / (W * 0.25f));
            score = 0.75f * score + 0.25f * temporal;
        }
        return score;
    }

    int chooseSingle(const vector<Candidate>& cands, bool left, bool trackValid, float previousX) {
        int best = -1; float bestScore = -1;
        const float center = W * 0.5f;
        for (int i = 0; i < (int)cands.size(); ++i) {
            float x = cands[i].lane.bottom.x;
            if (left && x >= center - 10.0f) continue;
            if (!left && x <= center + 10.0f) continue;
            float s = singleScore(cands[i], left, trackValid, previousX);
            if (s > bestScore) { bestScore = s; best = i; }
        }
        return best;
    }

    unsigned softFlags(const LaneLine& l, const LaneLine& r, float widthBottom, float expectedWidth) {
        unsigned f = 0;
        if (l.confidence < MIN_CONFIDENCE || r.confidence < MIN_CONFIDENCE) f |= VAL_CONFIDENCE;
        float cMax = max(l.colorRatio, r.colorRatio), cMin = min(l.colorRatio, r.colorRatio);
        bool colorOk = cMin >= MIN_COLOR_RATIO;
        // 완화 규칙: 한쪽 색상 증거가 충분하고, 쌍의 폭이 확정 이력 폭과 ±15 % 안에서 일치하면
        // 반대쪽은 약한 색상 증거(닳은 차선, 해질녘)만으로도 통과시킨다. 기하·폭 prior 가 강하게 맞는 쌍에 한함.
        if (!colorOk && cMax >= MIN_COLOR_RATIO && cMin >= MIN_COLOR_RATIO_WEAK && expectedWidth > 0 &&
            fabs(widthBottom / expectedWidth - 1.0f) < 0.15f)
            colorOk = true;
        if (!colorOk) f |= VAL_COLOR;
        return f;
    }

    string flagsToString(unsigned f) {
        if (f == VAL_OK) return "PASSED";
        if (f & VAL_NOT_BOTH) return "N/A";
        string s;
        if (f & VAL_GEOMETRY)   s += "GEOMETRY_FAILED;";
        if (f & VAL_COLOR)      s += "COLOR_FAILED;";
        if (f & VAL_CONFIDENCE) s += "CONFIDENCE_FAILED;";
        if (f & VAL_HELD)       s += "(HELD)";
        if (s.empty()) s = "REJECTED";
        return s;
    }

} // namespace

// ============================================================
// 8. 추적 초기화
// ============================================================
void LaneDetector::reset() {
    leftTrack_ = Track{};
    rightTrack_ = Track{};
    laneWidthEma_ = -1.0f;
    framesSinceConfirmed_ = -1;
    horizonY_ = TOP_Y_DEFAULT - TOP_Y_MARGIN;
}

// ============================================================
// 9. EMA 차선 추적
// ============================================================
void LaneDetector::updateTrack(Track& track, const LaneLine& measurement) {
    float a, b;
    if (getParams(measurement, a, b)) {
        if (track.valid) {
            float previousX = getX(track.a, track.b, BOTTOM_Y);
            float currentX = getX(a, b, BOTTOM_Y);
            if (fabs(currentX - previousX) > W * 0.25f) track = Track{};   // 급격한 점프 → 재초기화
        }
        if (track.valid) {
            float na = (1 - EMA_ALPHA) * track.a + EMA_ALPHA * a;
            float nb = (1 - EMA_ALPHA) * track.b + EMA_ALPHA * b;
            // 속도 EMA (관측 사이 프레임 수로 나누어 프레임당 변화량으로 정규화)
            float dt = (float)(track.missed + 1);
            track.va = 0.7f * track.va + 0.3f * (na - track.a) / dt;
            track.vb = 0.7f * track.vb + 0.3f * (nb - track.b) / dt;
            track.a = na; track.b = nb;
            track.colorRatio = (1 - COLOR_EMA_ALPHA) * track.colorRatio + COLOR_EMA_ALPHA * measurement.colorRatio;
        } else {
            track.a = a; track.b = b; track.va = track.vb = 0.0f;
            track.colorRatio = measurement.colorRatio;
        }
        track.valid = true;
        track.confidence = measurement.confidence;
        track.missed = 0;
    } else if (track.valid) {
        track.missed++;
        track.confidence *= 0.90f;      // V4: 0.75 (점선 간격 동안 너무 빨리 떨어짐)
        // 점선 간격 동안 등속 예측으로 위치 유지 (속도는 서서히 감쇠)
        track.a += track.va; track.b += track.vb;
        track.va *= 0.9f; track.vb *= 0.9f;
        if (track.missed > MAX_MISSED) track = Track{};
    }
}

// ============================================================
// 10. 메인 차선 검출 함수
// ============================================================
LaneResult LaneDetector::detect(const Mat& frame) {
    LaneResult result;
    if (frame.empty()) return result;

    // 이번 프레임의 ROI 상단 = 지평선 추정치 + 여유 (범위 제한)
    const float topY = min(TOP_Y_MAX, max(TOP_Y_MIN, horizonY_ + TOP_Y_MARGIN));
    result.roiTopY = topY;

    Mat resized;
    resize(frame, resized, Size(W, H));
    Mat bgr;
    if (resized.channels() == 4) cvtColor(resized, bgr, COLOR_BGRA2BGR);
    else if (resized.channels() == 1) cvtColor(resized, bgr, COLOR_GRAY2BGR);
    else bgr = resized;

    // ---- 1. 전처리 ----
    Mat gray, blurred;
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    // CLAHE 로 국소 대비를 올린 뒤 에지 추출: 역광으로 노면이 하얗게 날아간 구간·해질녘 저대비 구간에서
    // 차선 에지가 살아난다. (색상 마스크는 원본 gray 기준)
    Mat enhanced;
    clahe_->apply(gray, enhanced);
    GaussianBlur(enhanced, blurred, Size(5, 5), 0);
    Mat colorMask = makeColorMask(bgr, gray);
    // Canny 임계값을 ROI 노면 밝기 중앙값에 맞춰 조정 (밝은 낮: 45/135 근처, 해질녘: 20/60 까지 내려감)
    {
        Mat roiBand = blurred(Rect(0, (int)(H * 0.62f), W, (int)(H * 0.33f)));
        Mat small; resize(roiBand, small, Size(), 0.25, 0.25, INTER_AREA);
        vector<uchar> px(small.begin<uchar>(), small.end<uchar>());
        nth_element(px.begin(), px.begin() + px.size() / 2, px.end());
        double med = px[px.size() / 2];
        double low = min(45.0, max(20.0, 0.40 * med)), high = min(135.0, max(60.0, 1.20 * med));
        Canny(blurred, result.edges, low, high);
        result.cannyLow = (float)low; result.cannyHigh = (float)high;
    }

    // ---- 2. ROI ----
    Mat roiMask = Mat::zeros(H, W, CV_8UC1);
    vector<Point> roi = {
        Point(0, (int)(H * 0.99f)), Point((int)(W * 0.32f), (int)topY),
        Point((int)(W * 0.68f), (int)topY), Point(W - 1, (int)(H * 0.99f))
    };
    fillConvexPoly(roiMask, roi, Scalar(255));
    bitwise_and(result.edges, roiMask, result.roiEdges);
    bitwise_and(colorMask, roiMask, result.colorMask);   // 디버그 표시용 (ROI 내부만)

    // ---- 3. Hough Transform ----
    vector<Vec4i> lines;
    HoughLinesP(result.roiEdges, lines, 1, CV_PI / 180.0, 25, 25, 35);
    result.rawHoughCount = (int)lines.size();

    // ---- 4. 선분 필터링 ----
    vector<Segment> segments;
    for (const Vec4i& s : lines) {
        float dx = (float)(s[2] - s[0]), dy = (float)(s[3] - s[1]);
        if (fabs(dy) < 8.0f) continue;             // 수평에 가까운 선 제외
        float a = dx / dy;
        if (fabs(a) > 3.5f) continue;              // |dx/dy| 3.5 이상 (약 16도 이하) 제외
        float length = hypot(dx, dy);
        if (length < 25.0f) continue;
        float b = s[0] - a * s[1];
        float bottomX = getX(a, b, BOTTOM_Y);
        if (bottomX < -W * 0.1f || bottomX > W * 1.1f) continue;
        segments.push_back({ s, a, b, bottomX, length, evaluateColor(colorMask, s) });
    }
    result.filteredCount = (int)segments.size();

    // ---- 5. 군집화 → 후보 ----
    sort(segments.begin(), segments.end(), [](const Segment& p, const Segment& q) { return p.bottomX < q.bottomX; });
    vector<Candidate> candidates = buildCandidates(segments, colorMask, topY);
    for (const auto& c : candidates) {
        if (c.lane.bottom.x < W * 0.5f) result.leftClusters++; else result.rightClusters++;
    }

    // ---- 6. 좌우 차선 선택 : 쌍(pair) 탐색 ----
    const float center = W * 0.5f;
    float previousLeft = leftTrack_.valid ? getX(leftTrack_.a, leftTrack_.b, BOTTOM_Y) : 0.0f;
    float previousRight = rightTrack_.valid ? getX(rightTrack_.a, rightTrack_.b, BOTTOM_Y) : 0.0f;

    int bestL = -1, bestR = -1; float bestPairScore = -1;
    int validPairCount = 0, tried = 0;
    for (int i = 0; i < (int)candidates.size(); ++i) {
        if (candidates[i].lane.bottom.x >= center - 10.0f) continue;
        for (int j = 0; j < (int)candidates.size(); ++j) {
            if (candidates[j].lane.bottom.x <= center + 10.0f) continue;
            tried++;
            PairGeometry g = checkGeometry(candidates[i].a, candidates[i].b, candidates[j].a, candidates[j].b, laneWidthEma_, topY);
            if (!g.ok) continue;
            validPairCount++;
            // 쌍 점수: 개별 점수 + 색상 증거 + 차로 중심이 화면 중앙 근처 + 폭 prior
            float sL = singleScore(candidates[i], true, leftTrack_.valid, previousLeft);
            float sR = singleScore(candidates[j], false, rightTrack_.valid, previousRight);
            float color = 0.5f * (clamp01(candidates[i].lane.colorRatio / 0.4f) + clamp01(candidates[j].lane.colorRatio / 0.4f));
            float pairCenter = 0.5f * (candidates[i].lane.bottom.x + candidates[j].lane.bottom.x);
            float centerScore = clamp01(1.0f - fabs(pairCenter - center) / (W * 0.5f));
            float widthScore = laneWidthEma_ > 0 ? clamp01(1.0f - fabs(g.widthBottom - laneWidthEma_) / (0.5f * laneWidthEma_))
                                                 : clamp01(1.0f - fabs(g.widthBottom - 0.55f * W) / (0.5f * W));
            float score = 0.45f * 0.5f * (sL + sR) + 0.25f * color + 0.15f * centerScore + 0.15f * widthScore;
            if (score > bestPairScore) { bestPairScore = score; bestL = i; bestR = j; }
        }
    }
    result.pairsTried = tried;
    result.validPairs = validPairCount;

    LaneLine left, right;
    if (bestL >= 0 && bestR >= 0) {
        left = candidates[bestL].lane; right = candidates[bestR].lane;
    } else {
        // 기하 검증을 통과하는 쌍이 없으면 V4 방식(독립 선택)으로 후보를 유지 → 부분 검출/추적은 계속
        int l = chooseSingle(candidates, true, leftTrack_.valid, previousLeft);
        int r = chooseSingle(candidates, false, rightTrack_.valid, previousRight);
        if (l >= 0) left = candidates[l].lane;
        if (r >= 0) right = candidates[r].lane;
    }
    result.bothObserved = left.valid && right.valid;

    // ---- 7. EMA 추적 ----
    updateTrack(leftTrack_, left);
    updateTrack(rightTrack_, right);

    auto fromTrack = [topY](const Track& t) {
        LaneLine lane;
        if (!t.valid) return lane;
        lane.valid = true;
        lane.observed = (t.missed == 0);
        lane.usable = (t.missed <= RECENT_FRAMES);
        lane.missed = t.missed;
        lane.confidence = t.confidence;
        lane.colorRatio = t.colorRatio;
        lane.top = Point2f(getX(t.a, t.b, topY), topY);
        lane.bottom = Point2f(getX(t.a, t.b, BOTTOM_Y), BOTTOM_Y);
        return lane;
    };
    result.left = fromTrack(leftTrack_);
    result.right = fromTrack(rightTrack_);
    result.bothAvailable = result.left.valid && result.right.valid;

    // ---- 8. 추적된 차선 쌍 최종 검증 + 실패 원인 기록 ----
    unsigned flags = VAL_OK;
    if (!(result.left.usable && result.right.usable)) {
        flags = VAL_NOT_BOTH;
    } else {
        float la = 0, lb = 0, ra = 0, rb = 0;
        getParams(result.left, la, lb); getParams(result.right, ra, rb);
        PairGeometry g = checkGeometry(la, lb, ra, rb, laneWidthEma_, topY);
        result.vanishingY = g.vpY;
        if (!g.ok) flags |= VAL_GEOMETRY;
        flags |= softFlags(result.left, result.right, g.widthBottom, laneWidthEma_);

        // 기하는 통과했고 색상/신뢰도만 실패한 경우: 최근 HOLD_FRAMES 안에 확정 이력이 있으면 유지
        // (점선 간격·순간적인 조명 변화로 인한 REVIEW 깜빡임 방지, 원인은 그대로 기록)
        if (!(flags & VAL_GEOMETRY) && flags != VAL_OK &&
            framesSinceConfirmed_ >= 0 && framesSinceConfirmed_ < HOLD_FRAMES) {
            flags |= VAL_HELD;
        }
    }

    bool confirmed = (flags == VAL_OK) || ((flags & VAL_HELD) && !(flags & VAL_GEOMETRY));
    result.validationFlags = flags;
    result.validationReason = flagsToString(flags);
    result.pairValid = confirmed;
    result.pairRejected = result.bothAvailable && !confirmed;

    if (confirmed) {
        result.laneWidthPx = result.right.bottom.x - result.left.bottom.x;
        result.laneCenterX = 0.5f * (result.left.bottom.x + result.right.bottom.x);
        if (flags == VAL_OK) {
            framesSinceConfirmed_ = 0;
            // 지평선 추정치 갱신 (확정 쌍의 소실점 y)
            if (result.vanishingY > 0)
                horizonY_ = (1 - HORIZON_EMA_ALPHA) * horizonY_ + HORIZON_EMA_ALPHA * result.vanishingY;
            // 폭 prior 는 양쪽이 실제 관측된 프레임에서만 천천히 갱신 (잘못된 쌍이 prior 를 끌고 가지 않도록)
            if (result.left.observed && result.right.observed)
                laneWidthEma_ = laneWidthEma_ < 0 ? result.laneWidthPx
                                                  : (1 - WIDTH_EMA_ALPHA) * laneWidthEma_ + WIDTH_EMA_ALPHA * result.laneWidthPx;
        } else if (framesSinceConfirmed_ >= 0) framesSinceConfirmed_++;
        result.recognition = Recognition::CONFIRMED;
    } else {
        if (framesSinceConfirmed_ >= 0) framesSinceConfirmed_++;
        if (result.left.usable && result.right.usable) result.recognition = Recognition::REVIEW_REQUIRED;
        else if (result.left.usable || result.right.usable) result.recognition = Recognition::PARTIAL;
        else result.recognition = Recognition::NOT_DETECTED;
    }
    result.expectedLaneWidthPx = laneWidthEma_;
    result.framesSinceConfirmed = framesSinceConfirmed_;
    return result;
}
