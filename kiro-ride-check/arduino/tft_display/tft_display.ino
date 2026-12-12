// 키 측정 결과 TFT 표시 (2.4" TFT 터치 실드, 320x240 가로)
// 파이가 USB 시리얼(115200)로 보내는 명령을 받아 화면을 그림
//   MEAS                 → 측정 중 화면
//   RESULT,112.4,1.2     → 키, 오차 저장
//   MAP,<17글자>         → 기구별 상태(G/O/A/Y/R) → 결과 화면
//   HOLD                 → 다시 재기 안내
//   RESET                → 대기 화면
//   PING                 → PONG 답장 (연결 확인)
// 필요 라이브러리: MCUFRIEND_kbv, Adafruit GFX, Adafruit TouchScreen
// assets.h 는 make_assets.py 로 생성

#include <Adafruit_GFX.h>
#include <MCUFRIEND_kbv.h>
#include <TouchScreen.h>
#include "assets.h"

MCUFRIEND_kbv tft;

// ---- 터치 핀/보정값: TouchScreen_Calibr_native 예제 결과로 바꿔 넣기 ----
const int XP = 8;
const int XM = A2;
const int YP = A3;
const int YM = 9;
const int TS_LEFT = 907;
const int TS_RT = 136;
const int TS_TOP = 942;
const int TS_BOT = 139;
const int MINPRESSURE = 200;
const int MAXPRESSURE = 1000;
TouchScreen ts = TouchScreen(XP, YP, XM, YM, 300);

// ---- 기본 설정 ----
const long BAUD = 115200;
const int ROTATION = 1;                     // 가로
const int RIDE_COUNT = 17;
const unsigned long SCREEN_TIMEOUT = 30000; // 결과/HOLD 화면 30초 지나면 대기로
const unsigned long DOT_INTERVAL = 400;     // 측정 중 점 애니메이션

// ---- 화면 배치 (px) ----
const int SCREEN_W = 320;
const int CONTENT_TOP = 46;
const int CONTENT_BOTTOM = 192;
const int BOX_X = 8;
const int BOX_W = 304;
const int BOX_PAD = 6;
const int ROW_H = 19;
const int COL_W = 146;
const int SECTION_GAP = 4;
const int NAV_Y = 198;
const int NAV_H = 38;
const int PREV_X = 8;
const int NEXT_X = 202;
const int BTN_W = 110;

// ---- 색 (RGB565) ----
const uint16_t C_BG = 0xFFFF;
const uint16_t C_TEXT = 0x2965;
const uint16_t C_GRAY = 0x8C30;
const uint16_t C_LINE = 0xB595;
const uint16_t C_DIM = 0xD698;
const uint16_t C_HOLD_BG = 0xFF7B;
const uint16_t C_HOLD_FG = 0x61C0;

// 결과 구역: G 탈 수 있음 / O 보호자 동반 / A 36개월 미만 보호자 동반 / Y 직원 문의 / R 불가
const char SECTION_CODE[] = "GOAYR";
const int SECTION_COUNT = 5;
const uint16_t SECTION_BG[] = {0xEF9B, 0xFF7C, 0xFF7C, 0xFF7B, 0xFF5D};
const uint16_t SECTION_FG[] = {0x2281, 0x7142, 0x7142, 0x61C0, 0x78E3};

// 문구 번호 (assets.h 순서)
const int BIG_IDLE = 0;
const int BIG_MEAS = 1;
const int BIG_HOLD = 2;
const int MSG_IDLE = 0;
const int MSG_MEAS = 1;
const int MSG_HOLD = 2;
const int MSG_PREV = 3;
const int MSG_NEXT = 4;
const int MSG_CM = 5;

// 화면 상태
const int SCREEN_IDLE = 0;
const int SCREEN_MEAS = 1;
const int SCREEN_RESULT = 2;
const int SCREEN_HOLD = 3;

// 명령 번호
const int CMD_NONE = 0;
const int CMD_PING = 1;
const int CMD_MEAS = 2;
const int CMD_RESULT = 3;
const int CMD_MAP = 4;
const int CMD_HOLD = 5;
const int CMD_RESET = 6;
const int CMD_ERROR = 7;

// ---- 상태 변수 ----
int screen = SCREEN_IDLE;
int heightT = 0;   // 키, 0.1cm 단위 (112.4cm → 1124). 소수(float)를 안 써서 용량 절약
int errT = 0;      // 오차, 0.1cm 단위
char rideState[RIDE_COUNT + 1];
int page = 0;
int pageCount = 1;
unsigned long lastActive = 0;
unsigned long lastDot = 0;
int dotStep = 0;
bool touchLocked = false;

char line[40];
int lineLen = 0;

void setup() {
  Serial.begin(BAUD);
  uint16_t id = tft.readID();
  if (id == 0xD3D3) {
    id = 0x9341;   // ID를 못 읽는 실드 대비
  }
  tft.begin(id);
  tft.setRotation(ROTATION);
  rideState[0] = '\0';
  drawIdle();
  Serial.println("READY");
}

void loop() {
  // 1) 읽기
  int cmd = readCommand();
  int tx = -1;
  int ty = -1;
  bool touched = readTouch(tx, ty);

  // 2) 분기
  if (cmd == CMD_PING) {
    Serial.println("PONG");
  } else if (cmd == CMD_MEAS) {
    screen = SCREEN_MEAS;
    dotStep = 0;
    drawMeasuring();
    Serial.println("OK MEAS");
  } else if (cmd == CMD_RESULT) {
    char hBuf[8];
    char eBuf[8];
    formatTenths(heightT, hBuf);
    formatTenths(errT, eBuf);
    Serial.print("OK RESULT ");
    Serial.print(hBuf);
    Serial.print(" ");
    Serial.println(eBuf);
  } else if (cmd == CMD_MAP) {
    screen = SCREEN_RESULT;
    page = 0;
    pageCount = layoutPages(-1);
    lastActive = millis();
    drawResult();
    Serial.print("OK MAP PAGES ");
    Serial.println(pageCount);
  } else if (cmd == CMD_HOLD) {
    screen = SCREEN_HOLD;
    lastActive = millis();
    drawHold();
    Serial.println("OK HOLD");
  } else if (cmd == CMD_RESET) {
    screen = SCREEN_IDLE;
    drawIdle();
    Serial.println("OK RESET");
  } else if (cmd == CMD_ERROR) {
    Serial.print("ERR ");
    Serial.println(line);
  } else if (touched && !touchLocked) {
    touchLocked = true;
    lastActive = millis();
    if (screen == SCREEN_RESULT) {
      handlePageTouch(tx, ty);
    }
  } else if (!touched) {
    touchLocked = false;
  }

  // 3) 시간에 따른 출력
  if (screen == SCREEN_MEAS && millis() - lastDot >= DOT_INTERVAL) {
    lastDot = millis();
    dotStep = (dotStep + 1) % 3;
    drawDots();
  } else if ((screen == SCREEN_RESULT || screen == SCREEN_HOLD) && millis() - lastActive >= SCREEN_TIMEOUT) {
    screen = SCREEN_IDLE;
    drawIdle();
  }
}

// =================== 입력 ===================

// 한 줄이 다 들어오면 명령 번호, 아직이면 CMD_NONE
int readCommand() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') {
      continue;
    }
    if (c != '\n') {
      if (lineLen < (int)sizeof(line) - 1) {
        line[lineLen] = c;
        lineLen++;
      }
      continue;
    }
    line[lineLen] = '\0';
    lineLen = 0;
    return parseCommand();
  }
  return CMD_NONE;
}

int parseCommand() {
  if (strcmp(line, "PING") == 0) {
    return CMD_PING;
  } else if (strcmp(line, "MEAS") == 0) {
    return CMD_MEAS;
  } else if (strcmp(line, "HOLD") == 0) {
    return CMD_HOLD;
  } else if (strcmp(line, "RESET") == 0) {
    return CMD_RESET;
  } else if (strncmp(line, "RESULT,", 7) == 0) {
    char *comma = strchr(line + 7, ',');
    if (comma == NULL) {
      return CMD_ERROR;
    }
    *comma = '\0';
    int h = parseTenths(line + 7);
    int e = parseTenths(comma + 1);
    if (h < 0 || e < 0) {
      return CMD_ERROR;
    }
    heightT = h;
    errT = e;
    return CMD_RESULT;
  } else if (strncmp(line, "MAP,", 4) == 0) {
    if (strlen(line + 4) != RIDE_COUNT) {
      return CMD_ERROR;
    }
    strcpy(rideState, line + 4);
    return CMD_MAP;
  }
  return CMD_ERROR;
}

// 눌렸으면 true, 좌표는 tx, ty에 (가로 화면 기준)
bool readTouch(int &tx, int &ty) {
  TSPoint p = ts.getPoint();
  pinMode(XM, OUTPUT);   // 터치 읽은 뒤 LCD와 같이 쓰는 핀 복구
  pinMode(YP, OUTPUT);
  pinMode(XP, OUTPUT);
  pinMode(YM, OUTPUT);
  if (p.z < MINPRESSURE || p.z > MAXPRESSURE) {
    return false;
  }
  tx = map(p.y, TS_TOP, TS_BOT, 0, tft.width());
  ty = map(p.x, TS_RT, TS_LEFT, 0, tft.height());
  return true;
}

void handlePageTouch(int tx, int ty) {
  if (ty < NAV_Y) {
    return;
  }
  if (tx < PREV_X + BTN_W && page > 0) {
    page--;
    drawResult();
  } else if (tx > NEXT_X && page < pageCount - 1) {
    page++;
    drawResult();
  }
}

// =================== 화면 ===================

void drawIdle() {
  tft.fillScreen(C_BG);
  drawCentered(BIGMSG_BMP, BIGMSG_W, BIGMSG_H, BIG_IDLE, 95, C_TEXT);
  drawCentered(MSG_BMP, MSG_W, MSG_H, MSG_IDLE, 132, C_GRAY);
}

void drawMeasuring() {
  tft.fillScreen(C_BG);
  drawCentered(BIGMSG_BMP, BIGMSG_W, BIGMSG_H, BIG_MEAS, 80, C_TEXT);
  drawCentered(MSG_BMP, MSG_W, MSG_H, MSG_MEAS, 117, C_GRAY);
  drawDots();
}

void drawDots() {
  for (int i = 0; i < 3; i++) {
    uint16_t color = C_DIM;
    if (i == dotStep) {
      color = C_TEXT;
    }
    tft.fillCircle(144 + i * 16, 158, 5, color);
  }
}

void drawHold() {
  tft.fillScreen(C_HOLD_BG);
  drawCentered(BIGMSG_BMP, BIGMSG_W, BIGMSG_H, BIG_HOLD, 95, C_HOLD_FG);
  drawCentered(MSG_BMP, MSG_W, MSG_H, MSG_HOLD, 132, C_HOLD_FG);
}

void drawResult() {
  tft.fillScreen(C_BG);
  drawHeader();
  layoutPages(page);
  drawNav();
}

// 키 112.4 cm ±1.2
void drawHeader() {
  char buf[8];
  formatTenths(heightT, buf);
  int x = drawDigits(10, 8, buf, true, C_TEXT);
  x = drawGroup(MSG_BMP, MSG_W, MSG_H, MSG_CM, x + 4, 8 + DIGB_H - MSG_H, C_TEXT);
  char errBuf[9];
  errBuf[0] = '+';     // '+' 자리에 ± 그림
  formatTenths(errT, errBuf + 1);
  drawDigits(x + 8, 8 + DIGB_H - DIGS_H, errBuf, false, C_GRAY);
  tft.drawFastHLine(8, 42, 304, C_LINE);
}

// 구역들을 페이지에 차례로 배치
// target 페이지면 그 구역을 그림 (target = -1 이면 그리지 않고 세기만)
// 전체 페이지 수 반환
int layoutPages(int target) {
  int curPage = 0;
  int y = CONTENT_TOP;
  for (int s = 0; s < SECTION_COUNT; s++) {
    int total = countState(SECTION_CODE[s]);
    int done = 0;
    while (done < total) {
      int left = total - done;
      int rowsNeed = (left + 1) / 2;
      int rowsFit = (CONTENT_BOTTOM - y - TITLE_H - 2 * BOX_PAD - 2) / ROW_H;
      if (rowsFit < rowsNeed && y != CONTENT_TOP) {
        curPage++;      // 이 구역이 다 안 들어가면 다음 페이지에서 시작
        y = CONTENT_TOP;
        continue;
      }
      int rows = min(rowsNeed, rowsFit);
      int n = min(left, rows * 2);
      int boxH = TITLE_H + rows * ROW_H + 2 * BOX_PAD + 2;
      if (curPage == target) {
        drawSection(s, total, done, n, y, boxH);
      }
      done += n;
      y += boxH + SECTION_GAP;
    }
  }
  return curPage + 1;
}

// 구역 박스: 제목 (개수) + 기구 이름 2열
void drawSection(int s, int total, int start, int n, int y, int boxH) {
  uint16_t fg = SECTION_FG[s];
  tft.fillRoundRect(BOX_X, y, BOX_W, boxH, 6, SECTION_BG[s]);
  int x = drawGroup(TITLE_BMP, TITLE_W, TITLE_H, s, BOX_X + 10, y + BOX_PAD, fg);
  char buf[8];
  buf[0] = '(';
  itoa(total, buf + 1, 10);
  strcat(buf, ")");
  drawDigits(x + 6, y + BOX_PAD + TITLE_H - DIGS_H, buf, false, fg);
  for (int i = 0; i < n; i++) {
    int ride = nthRide(SECTION_CODE[s], start + i);
    int nx = BOX_X + 10 + (i % 2) * COL_W;
    int ny = y + BOX_PAD + TITLE_H + 4 + (i / 2) * ROW_H;
    drawGroup(NAME_BMP, NAME_W, NAME_H, ride, nx, ny, fg);
  }
}

void drawNav() {
  uint16_t prevColor = C_TEXT;
  uint16_t nextColor = C_TEXT;
  if (page == 0) {
    prevColor = C_DIM;
  }
  if (page >= pageCount - 1) {
    nextColor = C_DIM;
  }
  tft.drawRoundRect(PREV_X, NAV_Y, BTN_W, NAV_H, 6, prevColor);
  tft.drawRoundRect(NEXT_X, NAV_Y, BTN_W, NAV_H, 6, nextColor);
  int cy = NAV_Y + NAV_H / 2;
  int ty = cy - MSG_H / 2;
  // ◀ 이전
  tft.fillTriangle(PREV_X + 26, cy - 7, PREV_X + 26, cy + 7, PREV_X + 16, cy, prevColor);
  drawGroup(MSG_BMP, MSG_W, MSG_H, MSG_PREV, PREV_X + 40, ty, prevColor);
  // 다음 ▶
  drawGroup(MSG_BMP, MSG_W, MSG_H, MSG_NEXT, NEXT_X + 40, ty, nextColor);
  tft.fillTriangle(NEXT_X + 84, cy - 7, NEXT_X + 84, cy + 7, NEXT_X + 94, cy, nextColor);
  // 1/3
  char buf[8];
  itoa(page + 1, buf, 10);
  strcat(buf, "/");
  itoa(pageCount, buf + strlen(buf), 10);
  int w = textWidth(buf, false);
  drawDigits(160 - w / 2, cy - DIGS_H / 2, buf, false, C_GRAY);
}

// =================== 그리기 도우미 ===================

// 비트맵 묶음의 i번째를 (x, y)에 그리고, 오른쪽 끝 x 반환
int drawGroup(const uint8_t* const bmps[], const uint16_t widths[], int h, int i, int x, int y, uint16_t color) {
  const uint8_t *bmp = (const uint8_t *)pgm_read_ptr(&bmps[i]);
  int w = pgm_read_word(&widths[i]);
  tft.drawBitmap(x, y, bmp, w, h, color);
  return x + w;
}

void drawCentered(const uint8_t* const bmps[], const uint16_t widths[], int h, int i, int y, uint16_t color) {
  int w = pgm_read_word(&widths[i]);
  drawGroup(bmps, widths, h, i, (SCREEN_W - w) / 2, y, color);
}

// 숫자 문자열 그리기 (big = 큰 숫자), 오른쪽 끝 x 반환
int drawDigits(int x, int y, const char *s, bool big, uint16_t color) {
  for (int i = 0; s[i] != '\0'; i++) {
    int k = charIndex(s[i], big);
    if (k < 0) {
      continue;
    }
    if (big) {
      x = drawGroup(DIGB_BMP, DIGB_W, DIGB_H, k, x, y, color) + 1;
    } else {
      x = drawGroup(DIGS_BMP, DIGS_W, DIGS_H, k, x, y, color) + 1;
    }
  }
  return x;
}

int textWidth(const char *s, bool big) {
  int w = 0;
  for (int i = 0; s[i] != '\0'; i++) {
    int k = charIndex(s[i], big);
    if (k < 0) {
      continue;
    }
    if (big) {
      w += pgm_read_word(&DIGB_W[k]) + 1;
    } else {
      w += pgm_read_word(&DIGS_W[k]) + 1;
    }
  }
  return w;
}

// 숫자 글자표에서 위치, 없으면 -1
int charIndex(char c, bool big) {
  const char *chars = DIGS_CHARS;
  if (big) {
    chars = DIGB_CHARS;
  }
  const char *p = strchr(chars, c);
  if (p == NULL || c == '\0') {
    return -1;
  }
  return p - chars;
}

// "112.4" → 1124, "95" → 950. 숫자가 아니면 -1
int parseTenths(const char *s) {
  int value = 0;
  int digits = 0;
  while (*s >= '0' && *s <= '9') {
    value = value * 10 + (*s - '0');
    digits++;
    s++;
  }
  if (digits == 0 || digits > 3) {
    return -1;
  }
  value = value * 10;
  if (*s == '.') {
    s++;
    if (*s >= '0' && *s <= '9') {
      value = value + (*s - '0');
    }
  }
  return value;
}

// 1124 → "112.4"
void formatTenths(int t, char *buf) {
  itoa(t / 10, buf, 10);
  int n = strlen(buf);
  buf[n] = '.';
  buf[n + 1] = '0' + t % 10;
  buf[n + 2] = '\0';
}

int countState(char code) {
  int count = 0;
  for (int i = 0; rideState[i] != '\0'; i++) {
    if (rideState[i] == code) {
      count++;
    }
  }
  return count;
}

// 상태가 code인 기구 중 k번째 기구 번호, 없으면 -1
int nthRide(char code, int k) {
  for (int i = 0; rideState[i] != '\0'; i++) {
    if (rideState[i] == code) {
      if (k == 0) {
        return i;
      }
      k--;
    }
  }
  return -1;
}
