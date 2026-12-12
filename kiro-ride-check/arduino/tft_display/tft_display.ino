// led_map.ino — LED 지도판 (키 측정과 독립, 전원만 있으면 동작)
// 버튼(또는 시리얼 ROUTE,n)을 누르면 현위치에서 그 기구까지 LED가 하나씩 노랗게 켜지고,
// 도착하면 마지막 LED가 흰색으로 깜빡임 → 반복 → 15초 뒤 꺼짐
//
// 배선: 줄마다 핀 따로
//   줄1 D5 / 줄2 D6 / 줄3 D7 / 줄4 D8 / 줄5 D9 / 줄6 D10  (각 Din, 330Ω 있으면 중간에)
//   모든 줄 +5V 묶어서 5V, GND 묶어서 GND (많이 켜면 외부 5V 2A)
//   버튼: 한쪽 다리 핀, 다른 쪽 GND (INPUT_PULLUP, 누르면 LOW)
//
// ★ 숫자 규칙: STOP_LED = 그 줄 Din(데이터 들어가는 끝)부터 센 LED 번호 (1부터)
//   보통 줄은 Din = 현위치 쪽 → 1번이 현위치 옆
//   줄1은 거꾸로 설치 → 1번이 슈퍼바이킹 끝, 24번이 현위치 옆 (LINE_REVERSED = true)
//   길은 항상 현위치 쪽 끝에서 기구 LED까지 켜짐
//
// 시리얼 모니터 115200, 새 줄
//   TEST     → 줄마다 현위치 옆 LED 흰색 + 색 점이 바깥으로 이동 (방향·개수 확인)
//   ROUTE,n  → n번 기구 안내 (번호는 아래 STOP 표)
//   OFF      → 끄기

#include <Adafruit_NeoPixel.h>

// ===== 줄 =====
const int LINE_COUNT = 6;
const int LINE_PIN[LINE_COUNT] = {5, 6, 7, 8, 9, 10};
const int LINE_LEN[LINE_COUNT] = {24, 10, 4, 23, 31, 16};            // 줄별 LED 개수
const bool LINE_REVERSED[LINE_COUNT] = {true, false, false, false, false, false};
// 줄1은 Din이 바깥(슈퍼바이킹) 쪽 → 현위치가 마지막 LED

Adafruit_NeoPixel lines[LINE_COUNT];   // 길이·핀은 setup()에서 지정

// ===== 기구(정류장) =====  줄 번호는 0부터 (줄1 = 0)
const int STOP_COUNT = 14;
const char* STOP_NAME[STOP_COUNT] = {
  "MAGIC SWING",    // 0 매직스윙
  "SUPER VIKING",   // 1 슈퍼바이킹
  "FROG JUMP",      // 2 개구리점프
  "SWING BEAR",     // 3 스윙베어
  "DROP TOWER",     // 4 드롭타워
  "CAROUSEL",       // 5 회전목마
  "TEA CUP",        // 6 회전컵
  "KIDS ZONE",      // 7 키즈존 (꼬마기차·무당벌레·미니바이킹)
  "FAMILY COASTER", // 8 패밀리코스터
  "FLUME RIDE",     // 9 후룸라이드
  "SWING CHAIR",    // 10 회전그네
  "SWINGER",        // 11 스윙거
  "BUMPER CAR",     // 12 범퍼카
  "SUPER JUMP"      // 13 슈퍼점프
};
const int STOP_LINE[STOP_COUNT] = {0, 0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5};
const int STOP_LED[STOP_COUNT] = {           // Din부터 센 LED 번호 (1부터)
  14, 1,              // 줄1(거꾸로): 매직스윙, 슈퍼바이킹
  10,                 // 줄2: 개구리점프
  4,                  // 줄3: 스윙베어
  9, 17, 20, 23,      // 줄4: 드롭타워, 회전목마, 회전컵, 키즈존
  10, 19, 23, 28, 31, // 줄5: 패밀리코스터, 후룸라이드, 회전그네, 스윙거, 범퍼카
  16                  // 줄6: 슈퍼점프
};

// ===== 버튼 =====  (핀, 기구 번호) — 버튼 늘리면 여기 한 줄씩 추가
const int BTN_COUNT = 3;
const int BTN_PIN[BTN_COUNT] = {2, 3, 4};
const int BTN_STOP[BTN_COUNT] = {6, 9, 4};   // 회전컵, 후룸라이드, 드롭타워

// ===== 연출 =====
const int BRIGHTNESS = 60;
const unsigned long STEP_MS = 150;       // LED 하나 켜지는 간격
const unsigned long ARRIVE_MS = 1500;    // 도착 후 깜빡이는 시간
const unsigned long BLINK_MS = 250;
const unsigned long ROUTE_MS = 15000;    // 안내 전체 시간
const unsigned long DEBOUNCE_MS = 250;

int current = -1;              // 안내 중인 기구 번호, 없으면 -1
int litCount = 0;
bool testMode = false;
unsigned long routeStartMs = 0;
unsigned long lastStepMs = 0;
unsigned long arriveMs = 0;
unsigned long lastPressMs = 0;

char lineBuf[20];
int lineLen = 0;


// ------------------------------------------------------------ 헬퍼
// 현위치부터 k번째(0부터) → 실제 LED 번호
int pixelIndex(int line, int k) {
  if (LINE_REVERSED[line]) {
    return LINE_LEN[line] - 1 - k;
  }
  return k;
}

// 현위치에서 그 기구까지 켤 LED 개수
int stopSteps(int s) {
  int line = STOP_LINE[s];
  if (LINE_REVERSED[line]) {
    return LINE_LEN[line] - STOP_LED[s] + 1;
  }
  return STOP_LED[s];
}

// 눌린 버튼의 기구 번호. 안 눌렸으면 -1
int readButton() {
  if (millis() - lastPressMs < DEBOUNCE_MS) {
    return -1;
  }
  for (int b = 0; b < BTN_COUNT; b++) {
    if (digitalRead(BTN_PIN[b]) == LOW) {
      lastPressMs = millis();
      return BTN_STOP[b];
    }
  }
  return -1;
}

// 시리얼 명령. ROUTE,n → n / TEST → 100 / OFF → 101 / 없거나 모르면 -1
int readCommand() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c != '\n') {
      if (lineLen < (int)sizeof(lineBuf) - 1) {
        lineBuf[lineLen] = c;
        lineLen = lineLen + 1;
      }
      continue;
    }
    lineBuf[lineLen] = '\0';
    lineLen = 0;
    if (strncmp(lineBuf, "ROUTE,", 6) == 0) {
      int n = atoi(lineBuf + 6);
      if (n >= 0 && n < STOP_COUNT) {
        return n;
      }
      return -1;
    } else if (strcmp(lineBuf, "TEST") == 0) {
      return 100;
    } else if (strcmp(lineBuf, "OFF") == 0) {
      return 101;
    }
    return -1;
  }
  return -1;
}

void clearAll() {
  for (int l = 0; l < LINE_COUNT; l++) {
    lines[l].clear();
    lines[l].show();
  }
}

void startRoute(int s) {
  clearAll();
  current = s;
  testMode = false;
  litCount = 0;
  routeStartMs = millis();
  lastStepMs = millis();
  Serial.print("ROUTE,");
  Serial.print(s);
  Serial.print(",");
  Serial.print(STOP_NAME[s]);
  Serial.print(",LINE ");
  Serial.print(STOP_LINE[s] + 1);
  Serial.print(",LED ");
  Serial.print(STOP_LED[s]);
  Serial.print(",STEPS ");
  Serial.println(stopSteps(s));
}

void startTest() {
  clearAll();
  current = -1;
  testMode = true;
  litCount = 0;
  routeStartMs = millis();
  lastStepMs = millis();
  Serial.println("TEST");
}

void stopAll() {
  current = -1;
  testMode = false;
  clearAll();
  Serial.println("OFF");
}

uint32_t testColor(int line) {
  if (line == 0) return lines[0].Color(255, 0, 0);
  if (line == 1) return lines[0].Color(0, 255, 0);
  if (line == 2) return lines[0].Color(0, 0, 255);
  if (line == 3) return lines[0].Color(255, 160, 0);
  if (line == 4) return lines[0].Color(0, 200, 255);
  return lines[0].Color(255, 0, 200);
}

// 안내 중인 줄만 다시 그림
void drawRoute(unsigned long now) {
  int line = STOP_LINE[current];
  int stop = stopSteps(current);
  Adafruit_NeoPixel& strip = lines[line];
  strip.clear();
  for (int k = 0; k < litCount; k++) {
    strip.setPixelColor(pixelIndex(line, k), strip.Color(255, 160, 0));   // 노란 길
  }
  if (litCount == stop) {
    bool on = ((now - arriveMs) / BLINK_MS) % 2 == 0;
    if (on) {
      strip.setPixelColor(pixelIndex(line, stop - 1), strip.Color(255, 255, 255));
    } else {
      strip.setPixelColor(pixelIndex(line, stop - 1), 0);
    }
  }
  strip.show();
}

// 테스트: 줄마다 현위치 옆 LED(고정) + 점 하나가 바깥으로 이동 (전류 적게)
void drawTest() {
  for (int l = 0; l < LINE_COUNT; l++) {
    lines[l].clear();
    lines[l].setPixelColor(pixelIndex(l, 0), lines[l].Color(255, 255, 255));
    int k = litCount % LINE_LEN[l];
    lines[l].setPixelColor(pixelIndex(l, k), testColor(l));
    lines[l].show();
  }
}


// ------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
  for (int b = 0; b < BTN_COUNT; b++) {
    pinMode(BTN_PIN[b], INPUT_PULLUP);
  }
  for (int l = 0; l < LINE_COUNT; l++) {
    lines[l].updateType(NEO_GRB + NEO_KHZ800);
    lines[l].updateLength(LINE_LEN[l]);
    lines[l].setPin(LINE_PIN[l]);
    lines[l].begin();
    lines[l].setBrightness(BRIGHTNESS);
    lines[l].show();
  }
  Serial.println("LED_MAP READY");
}

void loop() {
  unsigned long now = millis();

  // 1) 읽기
  int btn = readButton();
  int cmd = readCommand();

  // 2) 분기
  if (btn != -1) {
    startRoute(btn);
  } else if (cmd >= 0 && cmd < STOP_COUNT) {
    startRoute(cmd);
  } else if (cmd == 100) {
    startTest();
  } else if (cmd == 101) {
    stopAll();
  } else if ((current != -1 || testMode) && now - routeStartMs >= ROUTE_MS) {
    stopAll();
  } else if (testMode && now - lastStepMs >= STEP_MS) {
    lastStepMs = now;
    litCount = litCount + 1;
    if (litCount >= 31) {
      litCount = 0;
    }
  } else if (current != -1) {
    int stop = stopSteps(current);
    if (litCount < stop && now - lastStepMs >= STEP_MS) {
      litCount = litCount + 1;
      lastStepMs = now;
      if (litCount == stop) {
        arriveMs = now;
      }
    } else if (litCount == stop && now - arriveMs >= ARRIVE_MS) {
      litCount = 0;
      lastStepMs = now;
    }
  }

  // 3) 출력 (30ms마다)
  static unsigned long lastDrawMs = 0;
  if (now - lastDrawMs >= 30) {
    lastDrawMs = now;
    if (testMode) {
      drawTest();
    } else if (current != -1) {
      drawRoute(now);
    }
  }
}
