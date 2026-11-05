#pragma once
// ============================================================
//  lane_detector.h  (V5)
//
//  V4 -> V5 변경 요약 (인터페이스는 V4와 호환, 필드만 추가됨)
//   - 검증 실패 원인 계측: validationFlags / validationReason
//       GEOMETRY_FAILED / COLOR_FAILED / CONFIDENCE_FAILED 를 분리 기록
//   - 좌/우 후보를 독립 선택하지 않고, 모든 (좌,우) 후보 쌍을 검증해
//     통과하는 쌍 중 최고 점수를 선택 (pair search)
//   - 색상 검증을 "추적선 중심 픽셀 1개"가 아니라 선 전체 구간 + 좌우 윈도우로 검사,
//     절대 HSV 임계값에 "주변 대비(local contrast)" 기반 적응형 마스크 추가
//   - 점선 대응: MAX_MISSED 4 -> 12, usable(최근 관측) 개념 추가
//   - 소실점(vanishing point) / 수렴성 검사로 차량 윤곽선(평행선) 쌍 제거
//   - 확정된 차로 폭 EMA(expectedLaneWidthPx)로 도로 경계(너무 넓음)·차량 윤곽(너무 좁음) 억제
// ============================================================

#include <opencv2/opencv.hpp>
#include <string>

struct LaneLine {
    bool valid = false;        // 추적선 존재 (V4와 동일)
    bool observed = false;     // 이번 프레임에 실제 관측됨 (V4와 동일)
    bool usable = false;       // V5: 최근 RECENT_FRAMES 이내 관측 → 인식/경고에 사용 가능
    int  missed = 0;           // V5: 마지막 관측 이후 지난 프레임 수
    float confidence = 0.0f;
    float colorRatio = 0.0f;   // V5: 선 전체 구간에서 허용 색상이 관측된 비율

    cv::Point2f top;
    cv::Point2f bottom;
};

// V5: 검증 실패 원인 비트 플래그
enum ValidationFlag : unsigned {
    VAL_OK          = 0,
    VAL_NOT_BOTH    = 1u << 0,   // 좌/우 중 한쪽이 없음 (N/A)
    VAL_GEOMETRY    = 1u << 1,   // 폭·수렴·소실점·교차 조건 실패
    VAL_COLOR       = 1u << 2,   // 색상 증거 부족
    VAL_CONFIDENCE  = 1u << 3,   // 후보 신뢰도 부족
    VAL_HELD        = 1u << 4    // 이번 프레임 색상 실패했지만 직전 확정 이력으로 유지 중
};

enum class Recognition { NOT_DETECTED, PARTIAL, REVIEW_REQUIRED, CONFIRMED };

struct LaneResult {
    LaneLine left;
    LaneLine right;

    bool bothObserved = false;
    bool bothAvailable = false;

    // 차선 쌍 검증 결과 (V4 호환)
    bool pairValid = false;
    bool pairRejected = false;

    float laneCenterX = -1.0f;
    float laneWidthPx = -1.0f;

    int rawHoughCount = 0;
    int filteredCount = 0;

    int leftClusters = 0;
    int rightClusters = 0;
    int validPairs = 0;           // V5: 기하 검증을 통과한 (좌,우) 쌍의 개수

    cv::Mat edges;
    cv::Mat roiEdges;

    // ---------------- V5 추가 ----------------
    unsigned    validationFlags = VAL_NOT_BOTH;
    std::string validationReason = "N/A";   // "PASSED", "COLOR_FAILED", "GEOMETRY_FAILED", ...
    Recognition recognition = Recognition::NOT_DETECTED;

    float expectedLaneWidthPx = -1.0f;      // 확정 이력 기반 차로 폭 EMA (-1: 이력 없음)
    float vanishingY = -1.0f;               // 좌/우 직선 교점의 y (분석 해상도 기준)
    int   pairsTried = 0;                   // 검증을 시도한 쌍의 개수
    int   framesSinceConfirmed = -1;        // 마지막 CONFIRMED 이후 프레임 수 (-1: 없음)
    float roiTopY = -1.0f;                  // 이번 프레임에 사용한 ROI 상단 y (지평선 추정치 + 여유)
    float cannyLow = 0, cannyHigh = 0;      // 이번 프레임의 Canny 임계값 (노면 밝기 적응)

    cv::Mat colorMask;                      // 디버그용 (허용 색상 마스크)
};

class LaneDetector {
public:
    LaneDetector() : clahe_(cv::createCLAHE(2.0, cv::Size(8, 8))) {}

    LaneResult detect(const cv::Mat& frame);
    void reset();

    // 분석 해상도 (V4와 동일)
    static constexpr int WIDTH  = 960;
    static constexpr int HEIGHT = 540;

private:
    struct Track {
        bool valid = false;
        float a = 0.0f;           // x = a*y + b
        float b = 0.0f;
        float confidence = 0.0f;
        float colorRatio = 0.0f;  // 색상 비율 EMA
        float va = 0.0f, vb = 0.0f;   // V5: 프레임당 변화량(속도) EMA → 미관측 프레임에서 등속 예측
        int missed = 0;
    };

    Track leftTrack_;
    Track rightTrack_;
    cv::Ptr<cv::CLAHE> clahe_;

    float laneWidthEma_ = -1.0f;      // 확정된 차로 폭 EMA
    float horizonY_ = 0.505f * HEIGHT; // 지평선(소실점 y) 추정치 EMA — ROI 상단을 이 값에 맞춰 움직임
    int   framesSinceConfirmed_ = -1;

    void updateTrack(Track& track, const LaneLine& measurement);
};
