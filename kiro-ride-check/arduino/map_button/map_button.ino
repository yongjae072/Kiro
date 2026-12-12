// map_button.ino — 버튼 보드 (버튼 Uno): 지도판 버튼 14개를 읽어서 LED 보드로 기구 번호를 보냄
// 버튼을 누르면 TX로 "4" 같은 번호 한 줄을 보냄 → LED 보드(map_led.ino)가 그 경로를 켬
//
// 배선
//   택트 버튼: 대각선 다리 하나 → 아래 핀, 반대 대각선 다리 → GND (저항 없음, 누르면 LOW)
//   이 보드 TX(D1) → LED 보드 D11,  GND ↔ GND
// 시리얼 9600 (LED 보드와 같아야 함). 번호 말고 다른 글자는 보내지 않음.
// 이 보드 시리얼 모니터에 번호(0~13)를 치고 엔터 → 버튼 누른 것과 똑같이 LED 보드로 전달

// ===== 버튼 핀 → 기구 번호 (LED 보드 번호와 같음) =====
const int BTN_COUNT = 14;
const int BTN_PIN[BTN_COUNT] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, A2, A0, A1};
const int BTN_STOP[BTN_COUNT] = {
  0,   // D2  매직스윙
  1,   // D3  슈퍼바이킹
  2,   // D4  개구리점프
  3,   // D5  스윙베어
  4,   // D6  드롭타워
  5,   // D7  회전목마
  6,   // D8  회전컵
  7,   // D9  키즈존
  8,   // D10 패밀리코스터
  9,   // D11 후룸라이드
  10,  // D12 회전그네
  11,  // A2  스윙거
  12,  // A0  범퍼카
  13   // A1  슈퍼점프
};

const long BAUD = 9600;
const unsigned long DEBOUNCE_MS = 300;

bool wasPressed[BTN_COUNT];
unsigned long lastSendMs = 0;

char lineBuf[10];
int lineLen = 0;


// ------------------------------------------------------------ 헬퍼
// 새로 눌린 버튼의 기구 번호. 없으면 -1
int readButton() {
  int found = -1;
  for (int b = 0; b < BTN_COUNT; b++) {
    bool pressed = (digitalRead(BTN_PIN[b]) == LOW);
    if (pressed && !wasPressed[b] && found == -1) {
      found = BTN_STOP[b];
    }
    wasPressed[b] = pressed;
  }
  if (found != -1 && millis() - lastSendMs < DEBOUNCE_MS) {
    return -1;
  }
  return found;
}


// ------------------------------------------------------------ setup / loop
// 시리얼 모니터에 친 번호. 번호(0~13)면 그 번호, 없거나 아니면 -1
int readTyped() {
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
    if (lineBuf[0] >= '0' && lineBuf[0] <= '9') {
      int n = atoi(lineBuf);
      if (n >= 0 && n < 14) {
        return n;
      }
    }
    return -1;
  }
  return -1;
}


void setup() {
  Serial.begin(BAUD);
  for (int b = 0; b < BTN_COUNT; b++) {
    pinMode(BTN_PIN[b], INPUT_PULLUP);
    wasPressed[b] = false;
  }
}

void loop() {
  // 1) 읽기: 버튼 또는 시리얼 모니터에 친 번호
  int stop = readButton();
  int typed = readTyped();
  if (stop == -1) {
    stop = typed;
  }

  // 2) 분기 → 3) 출력 (USB 화면과 LED 보드에 같이 나감)
  if (stop != -1) {
    lastSendMs = millis();
    Serial.println(stop);
    delay(40);
    Serial.println(stop);   // 혹시 한 번 놓칠까 봐 두 번 보냄 (LED 보드는 같은 번호면 그냥 다시 시작)
  }
  delay(5);
}
