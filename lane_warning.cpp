// ============================================================
//  lane_warning.cpp  (V5)  차선 이탈 위험 판단
// ============================================================

#include "lane_warning.h"

#include <algorithm>
#include <cmath>

using namespace std;

namespace {

    constexpr float IMAGE_WIDTH  = (float)LaneDetector::WIDTH;
    constexpr float IMAGE_HEIGHT = (float)LaneDetector::HEIGHT;

    // 카메라가 차량 중앙에 설치되었다고 가정 (오프셋이 있으면 여기만 수정)
    constexpr float VEHICLE_CENTER_X = IMAGE_WIDTH * 0.5f;

    // 차량 폭을 차로 폭의 비율로 표현: 승용차 1.8 m / 차로 3.5 m ≈ 0.51  → 반폭 0.26
    constexpr float VEHICLE_HALF_RATIO = 0.26f;

    // 판정 기준 높이
    constexpr float EVAL_Y = IMAGE_HEIGHT * 0.90f;

    // 임계값 (차로 폭 대비 비율)
    //   clearance = 차량 가장자리 ~ 차선 거리 / 차로 폭
    //   0.12 ≈ 3.5 m 차로에서 약 40 cm,  0.02 ≈ 7 cm (타이어가 차선에 닿는 수준)
    constexpr float CAUTION_CLEARANCE   = 0.12f;
    constexpr float DEPARTURE_CLEARANCE = 0.02f;

    // 시간 기반 임계값 (초 / 차로폭 비율 per 초) — setSourceFps() 에서 프레임 단위로 환산
    //   LANE_CHANGE_VEL_PER_SEC 0.24 : 차로 폭의 24 %/s ≈ 0.85 m/s 보다 빠르면 의도적 차로 변경으로 추정
    //   MOVING_AWAY_VEL_PER_SEC 0.045: 이보다 빠르게 차선에서 멀어지는 중이면 이탈 경보 대신 주의
    constexpr float LANE_CHANGE_VEL_PER_SEC = 0.24f;
    constexpr float MOVING_AWAY_VEL_PER_SEC = 0.045f;
    constexpr double CONFIRM_SEC  = 0.10;   // 상태 변경에 필요한 연속 시간 (30fps 에서 3 프레임, V4 유지)
    constexpr double HOLD_MIN_SEC = 0.33;   // 경고 최소 유지
    constexpr double GRACE_SEC    = 0.33;   // 검증 실패 시 이전 상태 유지

    // 카메라 장착 오프셋 자동 보정
    //   최근 CAMERA_CALIB_SEC 동안 확정 차로에서 잰 원시 편차의 '중앙값'을 카메라 오프셋으로 본다.
    //   중앙값이므로 차로 변경(수 초, ±0.5 점프)이나 표류(3~5 s)에는 거의 움직이지 않는다.
    constexpr bool   AUTO_CAMERA_OFFSET = true;
    constexpr double CAMERA_CALIB_SEC   = 20.0;
    constexpr int    CAMERA_MIN_SAMPLES = 90;     // 이보다 적으면 보정 안 함 (30fps 에서 3 s)
    constexpr float  CAMERA_OFFSET_MAX  = 0.20f;  // 보정 한계 (차로 폭 비율)

    float laneXAtY(const LaneLine& lane, float y) {
        float dy = lane.bottom.y - lane.top.y;
        if (fabs(dy) < 1e-4f) return lane.bottom.x;
        float t = (y - lane.top.y) / dy;
        return lane.top.x + t * (lane.bottom.x - lane.top.x);
    }

    bool isAlert(WarningState s) {
        return s == WarningState::LEFT_CAUTION || s == WarningState::RIGHT_CAUTION ||
               s == WarningState::LEFT_DEPARTURE || s == WarningState::RIGHT_DEPARTURE ||
               s == WarningState::LEFT_LANE_CHANGE || s == WarningState::RIGHT_LANE_CHANGE;
    }
    bool isDepartureLike(WarningState s) {
        return s == WarningState::LEFT_DEPARTURE || s == WarningState::RIGHT_DEPARTURE ||
               s == WarningState::LEFT_LANE_CHANGE || s == WarningState::RIGHT_LANE_CHANGE;
    }

} // namespace

const char* LaneWarning::toString(WarningState s) {
    switch (s) {
    case WarningState::NORMAL:             return "NORMAL";
    case WarningState::LEFT_CAUTION:       return "LEFT_CAUTION";
    case WarningState::RIGHT_CAUTION:      return "RIGHT_CAUTION";
    case WarningState::LEFT_DEPARTURE:     return "LEFT_DEPARTURE";
    case WarningState::RIGHT_DEPARTURE:    return "RIGHT_DEPARTURE";
    case WarningState::LEFT_LANE_CHANGE:   return "LEFT_LANE_CHANGE(intent?)";
    case WarningState::RIGHT_LANE_CHANGE:  return "RIGHT_LANE_CHANGE(intent?)";
    case WarningState::LIMITED_VISIBILITY: return "LIMITED_VISIBILITY";
    case WarningState::NO_LANE:            return "NO_LANE";
    }
    return "UNKNOWN";
}

void LaneWarning::setSourceFps(double fps) {
    if (!(fps > 1.0) || fps > 240.0) fps = 30.0;
    fps_ = fps;
    laneChangeVelPerFrame_ = (float)(LANE_CHANGE_VEL_PER_SEC / fps);
    movingAwayVelPerFrame_ = (float)(MOVING_AWAY_VEL_PER_SEC / fps);
    confirmFrames_ = max(2, (int)lround(CONFIRM_SEC * fps));
    holdMinFrames_ = max(3, (int)lround(HOLD_MIN_SEC * fps));
    graceFrames_   = max(3, (int)lround(GRACE_SEC * fps));
}

void LaneWarning::reset() {
    previousCandidate_ = WarningState::NO_LANE;
    lastOutput_ = WarningState::NO_LANE;
    stableFrames_ = 0;
    holdFrames_ = 0;
    graceLeft_ = 0;
    hasPrevOffset_ = false;
    prevOffset_ = 0.0f;
    velocityEma_ = 0.0f;
    noOffsetFrames_ = 0;
    // 카메라 보정값은 reset() 에서 지우지 않는다 (영상 내내 유지되는 물리적 장착 상태)
}

WarningResult LaneWarning::evaluate(const LaneResult& lane) {
    WarningResult result;
    result.leftObserved = lane.left.usable;
    result.rightObserved = lane.right.usable;

    const bool bothUsable = lane.left.usable && lane.right.usable;
    const bool confirmed = bothUsable && lane.pairValid;
    result.basedOnConfirmedLane = confirmed;

    // ------------------------------------------------------------
    // 1. 차로 폭 / 차로 중심 추정
    // ------------------------------------------------------------
    float laneWidth = -1.0f, laneCenter = -1.0f;
    float leftX = 0, rightX = 0;
    if (confirmed) {
        leftX = laneXAtY(lane.left, EVAL_Y);
        rightX = laneXAtY(lane.right, EVAL_Y);
        laneWidth = rightX - leftX;
        laneCenter = 0.5f * (leftX + rightX);
    } else if ((lane.left.usable != lane.right.usable) && lane.expectedLaneWidthPx > 0) {
        // 한쪽 차선만 보이는 경우: 확정 이력의 차로 폭으로 중심을 추정 (신뢰도 낮음 → 경고 보류, 주의만)
        laneWidth = lane.expectedLaneWidthPx;
        if (lane.left.usable) { leftX = laneXAtY(lane.left, EVAL_Y);  laneCenter = leftX + 0.5f * laneWidth; rightX = leftX + laneWidth; }
        else                  { rightX = laneXAtY(lane.right, EVAL_Y); laneCenter = rightX - 0.5f * laneWidth; leftX = rightX - laneWidth; }
    }

    WarningState candidate;
    if (laneWidth <= 1.0f) {
        // 차로 정보 없음
        candidate = (lane.left.valid || lane.right.valid) ? WarningState::LIMITED_VISIBILITY : WarningState::NO_LANE;
        hasPrevOffset_ = false;
        // 짧은 공백(유예 시간 이내) 동안은 마지막 횡속도를 유지한다. 차로를 넘는 순간 몇 프레임 동안 쌍이 끊기는데,
        // 여기서 속도를 지우면 새 차로가 잡힌 직후 "정지 + 차선에 닿음" 으로 보여 이탈 오경보가 난다.
        if (++noOffsetFrames_ > graceFrames_) velocityEma_ = 0.0f;
    } else {
        noOffsetFrames_ = 0;
        // ------------------------------------------------------------
        // 2. 편차 / 여유 거리 계산
        // ------------------------------------------------------------
        const float halfVehicle = VEHICLE_HALF_RATIO * laneWidth;
        const float vehicleLeft = VEHICLE_CENTER_X - halfVehicle;
        const float vehicleRight = VEHICLE_CENTER_X + halfVehicle;

        float rawOffset = (VEHICLE_CENTER_X - laneCenter) / laneWidth;

        // 카메라 오프셋 보정 (초기 구간 평균 → 고정)
        if (AUTO_CAMERA_OFFSET && confirmed && fabs(rawOffset) < 0.45f) {
            const size_t cap = (size_t)max(60.0, CAMERA_CALIB_SEC * fps_);
            if (offsetHistory_.size() < cap) offsetHistory_.push_back(rawOffset);
            else { offsetHistory_[historyPos_] = rawOffset; historyPos_ = (historyPos_ + 1) % cap; }
            if (offsetHistory_.size() >= (size_t)CAMERA_MIN_SAMPLES && (offsetHistory_.size() % 15 == 0 || !cameraCalibrated_)) {
                vector<float> tmp(offsetHistory_);
                nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
                cameraOffset_ = max(-CAMERA_OFFSET_MAX, min(CAMERA_OFFSET_MAX, tmp[tmp.size() / 2]));
                cameraCalibrated_ = true;
            }
        }
        const float camShiftPx = cameraOffset_ * laneWidth;   // 보정 후 차량 중심 = 화면 중심 − 오프셋
        result.offsetRatio = rawOffset - cameraOffset_;
        result.cameraOffsetRatio = cameraOffset_;
        result.cameraCalibrated = cameraCalibrated_;
        if (lane.left.usable)  result.leftClearancePx = (vehicleLeft - camShiftPx) - leftX;
        if (lane.right.usable) result.rightClearancePx = rightX - (vehicleRight - camShiftPx);

        const float leftClear = ((vehicleLeft - camShiftPx) - leftX) / laneWidth;      // 비율
        const float rightClear = (rightX - (vehicleRight - camShiftPx)) / laneWidth;

        // 횡방향 속도 (EMA)
        if (hasPrevOffset_) {
            float v = result.offsetRatio - prevOffset_;
            // 차로 쌍이 옆 차로로 재할당되면 편차가 ±0.5 이상 점프한다. 이것은 차량의 실제 횡이동이 아니므로
            // 속도 EMA 에 넣지 않는다 (넣으면 차로 변경 직후 수 프레임 동안 반대 방향 고속 이동으로 오판 → 오경보)
            if (fabs(v) < 0.3f) velocityEma_ = 0.7f * velocityEma_ + 0.3f * v;
        }
        prevOffset_ = result.offsetRatio;
        hasPrevOffset_ = true;
        result.lateralVelocity = velocityEma_;

        // ------------------------------------------------------------
        // 3. 상태 후보 결정
        // ------------------------------------------------------------
        candidate = WarningState::NORMAL;
        const bool fastLeft  = velocityEma_ < -laneChangeVelPerFrame_;   // 의도적 차로 변경 수준
        const bool fastRight = velocityEma_ >  laneChangeVelPerFrame_;
        const bool awayFromLeft  = velocityEma_ >  movingAwayVelPerFrame_;  // 좌측 차선에서 멀어지는 중
        const bool awayFromRight = velocityEma_ < -movingAwayVelPerFrame_;  // 우측 차선에서 멀어지는 중

        // 차로 변경이 진행 중인가: 우측 차로 변경을 안내하던 중 쌍이 옆 차로로 넘어가면, 같은 물리적 차선이
        // 이제 새 차로의 '좌측' 차선이 된다. 그 선에 아직 닿아 있는 것은 같은 기동의 연속이지 새 이탈이 아니다.
        const bool rightChangeInProgress = lastOutput_ == WarningState::RIGHT_LANE_CHANGE && !fastLeft;
        const bool leftChangeInProgress  = lastOutput_ == WarningState::LEFT_LANE_CHANGE  && !fastRight;

        // 차선에 닿아 있어도 그 차선에서 멀어지는 중(차로 변경 직후 반대쪽 차선 근처, 표류 후 복귀)이면
        // 이탈 '경보'가 아니라 '주의'만 표시 — 오경보 방지
        if (confirmed && leftClear <= DEPARTURE_CLEARANCE && leftClear <= rightClear)
            candidate = fastLeft ? WarningState::LEFT_LANE_CHANGE
                      : rightChangeInProgress ? WarningState::RIGHT_LANE_CHANGE
                      : awayFromLeft ? WarningState::LEFT_CAUTION
                                     : WarningState::LEFT_DEPARTURE;
        else if (confirmed && rightClear <= DEPARTURE_CLEARANCE)
            candidate = fastRight ? WarningState::RIGHT_LANE_CHANGE
                      : leftChangeInProgress ? WarningState::LEFT_LANE_CHANGE
                      : awayFromRight ? WarningState::RIGHT_CAUTION
                                      : WarningState::RIGHT_DEPARTURE;
        else if (leftClear <= CAUTION_CLEARANCE && leftClear <= rightClear)
            candidate = WarningState::LEFT_CAUTION;
        else if (rightClear <= CAUTION_CLEARANCE)
            candidate = WarningState::RIGHT_CAUTION;
        else if (!confirmed)
            candidate = WarningState::LIMITED_VISIBILITY;   // 한쪽 차선만으로는 NORMAL 을 단정하지 않음
    }

    // ------------------------------------------------------------
    // 4. 검증 실패 시 유예(grace): 직전까지 확정 차로가 있었다면 잠시 이전 상태 유지
    // ------------------------------------------------------------
    if (confirmed) {
        graceLeft_ = graceFrames_;
    } else if (candidate == WarningState::LIMITED_VISIBILITY && graceLeft_ > 0 && isAlert(lastOutput_)) {
        graceLeft_--;
        result.heldFrames = graceFrames_ - graceLeft_;
        result.state = lastOutput_;
        return result;
    }

    // ------------------------------------------------------------
    // 5. 안정화: CONFIRM_FRAMES 연속 같은 후보일 때만 출력 변경, 경고는 최소 HOLD_MIN_FRAMES 유지
    // ------------------------------------------------------------
    if (candidate == previousCandidate_) stableFrames_++;
    else { previousCandidate_ = candidate; stableFrames_ = 1; }

    if (holdFrames_ > 0) holdFrames_--;

    bool canSwitch = stableFrames_ >= confirmFrames_;
    // 경고 유지 중에는 더 강한 경고(이탈)로만 즉시 전환, 완화는 홀드 종료 후
    const bool noInfo = candidate == WarningState::LIMITED_VISIBILITY || candidate == WarningState::NO_LANE;
    if (canSwitch && holdFrames_ > 0 && isAlert(lastOutput_) && !isDepartureLike(candidate) && !noInfo)
        canSwitch = false;

    if (canSwitch && candidate != lastOutput_) {
        lastOutput_ = candidate;
        if (isAlert(candidate)) holdFrames_ = holdMinFrames_;
    }
    // 아직 확정 전이면 이전 출력을 유지 (V4 처럼 LIMITED_VISIBILITY 로 깜빡이지 않음)
    result.state = lastOutput_;
    return result;
}
