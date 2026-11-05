#pragma once
// ============================================================
//  lane_warning.h  (V5)
//
//  V4 -> V5 변경 요약
//   - 판단 기준을 픽셀 고정값(65px, 15px, 70px) 대신 "차로 폭 대비 비율"로 변경
//       → 해상도·카메라 화각이 달라도 같은 의미를 가짐
//   - 검증 1프레임 실패마다 reset() 하지 않고, 최근 확정 이력이 있으면 GRACE 프레임 동안 상태 유지
//   - 횡방향 속도(lateral velocity)로 "급격한 의도적 차로 변경" vs "서서히 벗어남(졸음·부주의)" 구분
//       → 의도적 변경으로 추정되면 LANE_CHANGE(안내), 아니면 DEPARTURE(경고)
//       (영상만으로 운전자 의도를 확정할 수 없으므로 '추정'임을 명시)
//   - V5.1: 차선에 닿아 있어도 그 차선에서 '멀어지는 중'이면 DEPARTURE 대신 CAUTION
//       (차로 변경 직후 반대쪽 차선 근처, 표류 후 복귀 중 오경보 제거)
//   - V5.1: 시간 기반 임계값을 영상 FPS 로 정규화 (setSourceFps)
// ============================================================

#include "lane_detector.h"
#include <vector>

enum class WarningState {
    NORMAL,
    LEFT_CAUTION,
    RIGHT_CAUTION,
    LEFT_DEPARTURE,
    RIGHT_DEPARTURE,
    LEFT_LANE_CHANGE,      // V5: 의도적 차로 변경 추정 (경고 대신 안내)
    RIGHT_LANE_CHANGE,
    LIMITED_VISIBILITY,
    NO_LANE
};

struct WarningResult {
    WarningState state = WarningState::NO_LANE;

    float leftClearancePx = -1.0f;    // 차량 좌측 가장자리 ~ 좌측 차선 (px, 분석 해상도)
    float rightClearancePx = -1.0f;

    bool leftObserved = false;
    bool rightObserved = false;

    // V5 추가
    float offsetRatio = 0.0f;         // (차량중심 - 차로중심) / 차로폭.  +: 우측으로 치우침
    float lateralVelocity = 0.0f;     // offsetRatio 의 프레임당 변화량 (EMA)
    bool  basedOnConfirmedLane = false;
    int   heldFrames = 0;             // 검증 실패 중 이전 상태를 유지한 프레임 수
    float cameraOffsetRatio = 0.0f;   // 자동 보정된 카메라 장착 오프셋 (차로 폭 비율, +: 카메라가 차량 중심보다 오른쪽)
    bool  cameraCalibrated = false;
};

class LaneWarning {
public:
    WarningResult evaluate(const LaneResult& lane);
    void reset();

    // V5.1: 영상 FPS 를 알려주면 시간 기반 임계값(초)을 프레임 단위로 환산한다. 기본 30 fps.
    void setSourceFps(double fps);

    static const char* toString(WarningState s);

private:
    double fps_ = 30.0;
    float laneChangeVelPerFrame_ = 0.008f;   // 차로 폭 비율 / 프레임
    float movingAwayVelPerFrame_ = 0.0015f;  // '멀어지는 중' 판정 데드밴드
    int confirmFrames_ = 3, holdMinFrames_ = 10, graceFrames_ = 10;

    WarningState previousCandidate_ = WarningState::NO_LANE;
    WarningState lastOutput_ = WarningState::NO_LANE;
    int stableFrames_ = 0;
    int holdFrames_ = 0;        // 경고 상태 최소 유지
    int graceLeft_ = 0;         // 검증 실패 시 이전 상태 유지 가능 프레임

    int   noOffsetFrames_ = 0;  // 차로 정보가 없는 연속 프레임 수

    // 카메라 장착 오프셋 자동 보정: 블랙박스는 보통 룸미러 옆(차량 중심에서 좌/우로 치우침)에 달린다.
    // 초기 CALIB 구간 동안 확정 차로에서 잰 편차의 평균을 "카메라 오프셋"으로 보고 이후 편차에서 뺀다.
    // (가정: 운전자는 평균적으로 차로 중앙을 달린다. 보정값은 ±CAMERA_OFFSET_MAX 로 제한)
    std::vector<float> offsetHistory_;   // 최근 확정 프레임의 원시 편차 (링 버퍼)
    size_t historyPos_ = 0;
    float  cameraOffset_ = 0.0f; bool cameraCalibrated_ = false;
    bool  hasPrevOffset_ = false;
    float prevOffset_ = 0.0f;
    float velocityEma_ = 0.0f;
};
