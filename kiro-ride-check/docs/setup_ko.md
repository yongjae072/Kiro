# Ride Check Station — 노트북 실행 순서

## 0. 준비 (한 번만)
```
pip install pyserial scikit-learn pandas scipy joblib
```
아두이노 스케치 위치: 문서\Arduino\tft_display, esp32_sensor, led_map

## 1. TFT (Uno + 2.4" 실드)
1. tft_display.ino 열기 → 보드 **Arduino Uno** → 업로드
2. 시리얼 모니터 115200 → `TFT_ID,0x...` `READY` 뜨는지, `PING` 치면 `PONG`
3. 시리얼 모니터 닫고 (포트 잡고 있으면 파이썬이 못 엶)
4. `python station.py --tft-test` → 가짜 결과 3개 + HOLD 화면 나오면 OK
- 화면이 거꾸로면 setRotation(1) → 3
- 용량 초과 나면: MCUFRIEND_kbv.cpp 맨 위 안 쓰는 `SUPPORT_` 줄 주석 처리

## 2. 초음파 (ESP32)
1. esp32_sensor.ino 맨 위 WIFI_SSID / WIFI_PASS = 노트북이 붙은 핫스팟
2. 보드 ESP32 Dev Module, COM5 업로드 (Connecting...에서 멈추면 BOOT 꾹)
3. 시리얼 모니터: `DIST,48.3,OK  WIFI_OK 192.168...`
4. `python station.py --sonar` → `HEAD 125.0cm` 같은 줄이 뜨면 OK
- 아무것도 안 오면: 윈도우 방화벽에서 Python 허용(공용 네트워크 포함)
- 폰 핫스팟이 기기끼리 통신을 막는 경우 → 노트북 모바일 핫스팟을 켜고 ESP32를 거기에 연결
- ECHO는 분압 필수 (1kΩ → GPIO18, GPIO18 → 2kΩ → GND)

## 3. 마커 배경판 (11/30 관절 분절 방식부터 필수)
1. `aruco_markers_A4.pdf` 인쇄 — **실제 크기 100%** (페이지 맞춤 X), 흰 여백 자르지 말 것
2. 검은 사각형 한 변 실측 → config `marker_size_cm`
3. 배경판에 TOP ^ 위로 붙이기 (카메라에서 볼 때): 0 왼아래 / 1 오른아래 / 2 왼위 / 3 오른위
4. 발자국은 배경판 바로 앞 (아이가 판에 거의 등 붙이고 서게)
5. 각 마커 **중심** 위치 실측 → config `markers` : [x, y]
   - x = 발자국 중심에서 좌우 cm (오른쪽 +), y = 바닥에서 높이 cm
6. `python measure.py` → 화면에 마커 4개 초록 테두리 + 아이 전신이 한 화면에 들어오는지 확인
7. 높이 아는 막대를 판 앞에 세우고 `direct` 값이 맞는지 확인

## 4. config.json
- camera_index: 외장 웹캠 번호 (내장캠이 0이면 1)
- rotate: 세로 설치면 cw 또는 ccw
- marker_size_cm / markers / footprint_x_cm: 위 3번 실측값
- sonar_height_cm: 바닥~센서 앞면 실측 (기본 155)
- tft_port: auto (안 잡히면 "COM6"처럼 직접)
- height_model_path / trust_model_path: AI 모델 파일 (없으면 단순 합 + 규칙으로 동작)
- (삭제됨) camera_height_cm, horizon_y_px — 옛 바닥 기준 공식용

## 5. 본 실행
```
python station.py              전부
python station.py --no-sonar   초음파 없이
python station.py --no-tft     TFT 없이
```
- [스페이스] 측정, [r] 리셋, [q] 종료
- 자동 측정: `python station.py --auto` — 발자국 위에서 1초 가만히 있으면 측정, 내려가면 다시 대기,
  HOLD 뒤 그대로 서 있으면 3초 후 재측정, 결과 뒤 사람이 떠나고 5초 지나면 RESET
  - **데이터 수집(S1~S3)에는 쓰지 않음.** 수집 끝난 뒤 시험·60분 무인 실행용
  - 기준값은 station.py 위쪽 AUTO_* (흔들림 기준 AUTO_STILL_CM 1.5 — 잘 안 켜지면 로그 보고 조정)
- 분석 화면 (팀·교수님용, 손님은 TFT만 봄)
  - 왼쪽: 카메라 + 마디 색 선 + 마디 길이(cm)
  - 오른쪽: 진행 단계(MARKERS → POSE → SEGMENTS → AI → DECISION), 마디 5개 + 합, 실시간 자세 값,
    기준선(단순 합) vs AI 보정 키, 지연시간(ms), 기구 기준별 확률 막대(초록/노랑/빨강), 자세 경고, 자동 측정 진행 막대
  - 느리면 station.py의 LIVE_POSE_EVERY를 3으로
- 창 왼쪽 위 `MARKERS 4/4` 초록이어야 정상 (2~3개 주황 = 되긴 함, 0~1 빨강 = 측정 불가)
- 판정: Φ 확률 (초록 ≥ 0.99 / 빨강 ≤ 0.05). `thresholds.json`(4_train.py가 만듦)이 있으면 그 값
- 결과 화면에 지연시간 [ms] 표시 (측정 시작 → TFT 결과 전송)
- 카메라 끊기면 TFT HOLD + 5번 다시 열기 시도
- 로그
  - log.csv: 측정 1번당 1줄 — 모델 결과 + 섀도 기준선(AI 없이 단순 합, base_*) + latency_ms + 특징값
  - loop_log.csv: 1초마다 HEARTBEAT + START/MEASURE/CAM_FAIL/STOP (가동률·오류 계산용)
- 항목이 바뀐 옛 log.csv는 첫 측정 때 log_old*.csv로 자동으로 옮겨짐

## 6. LED 지도판 (따로 노는 Uno)
1. led_map.ino 업로드 (라이브러리 Adafruit NeoPixel)
2. 시리얼 모니터에 `TEST` → 줄마다 색 다르게 켜짐 → 배선 확인
3. LINE_LEN(줄별 LED 개수), BTN_LINE/BTN_STOP(기구 위치)만 실제로 세서 수정
4. 버튼 A/B/C = 회전컵 / 후룸라이드 / 드롭타워

## 7. 데이터 수집 (사전 선언: preregistration-2026-12-02)
| 세션 | 사람 | 명령 |
|---|---|---|
| S1, S2 (학습·검증) | 팀원 6명 | `python 3_collect_data.py --session S1` |
| S3 (잠근 테스트) | 팀원 6명 + 외부 3명 | `python station.py --session S3` |

- 수집 전에 height_model / trust_model .joblib 이 폴더에 있으면 다른 곳으로 옮기기 (S1·S2는 모델 없이)
- 콘솔: 사람 ID (P01~P06, E01~E03) → 정답 키 측정자 1, 2 (각자 2회 평균). 두 값 0.5cm 넘게 차이 나면 다시 재기
- 창 아래 세트 라벨대로 자세 → [스페이스]. 11세트: A×3, B, C×2, D, E, F, G, H
  - A_STRAIGHT 바른 자세(판에 붙어서) / B_10CM 판에서 10cm / C_KNEE_BENT 무릎 살짝 / D_LEAN 몸 기울임
  - E_HEAD_TILT 고개 기울임 / F_TIPTOE 까치발 / G_OFF_CENTER 발자국 옆 / H_STRAIGHT_AGAIN 다시 바른 자세
- [x] 방금 세트 취소 (자세 잘못 잡았을 때), [n] 다음 사람, [q] 저장하고 종료
- 저장: data/S1_frames.csv, data/S1_bursts.csv … (사람 1명 끝나거나 종료할 때 기록)
- 세션마다 카메라·배경판 셋업 사진 찍기. 설치 바뀌면 그 세션 다시 찍기
- S3 데이터·결과는 최종 평가 전까지 열어보지 않기

## 8. 학습 (S1·S2 끝난 뒤)
```
python 4_train.py
```
- 사람 1명씩 빼고 검증(LOPO) → 보정 모델 A(선형 / GB 중 선택), 신뢰 모델 B(쓸모 있을 때만)
- 단순 합보다 못하면 height_model.joblib 저장 안 함 (그대로 보고)
- 결과: results/train_*.txt, 모델 파일, thresholds.json (초록·빨강 확률 기준)
- 옛 모델 파일은 *_old_날짜.joblib 으로 자동 이동

## 9. 최종 평가 (S3 끝난 뒤, 한 번만)
```
python 4_train.py --final
```
- 기준선 / 첫 모델 / 최종 모델 MAE 표, 사람 단위 부트스트랩 95% CI, Wilcoxon, 외부 3명 따로, 가상 기준선 판정표
- 결과: results/final_*.txt, results/final_bursts_*.csv → 리포트 Section 5 그대로 사용
- 다시 돌리면 막힘 (--again은 리포트에 사유 적을 때만)
