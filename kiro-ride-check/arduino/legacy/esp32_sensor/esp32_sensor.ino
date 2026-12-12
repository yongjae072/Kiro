// esp32_sensor.ino — 행거 위 HC-SR04 거리값을 와이파이(UDP 5005)로 노트북에 보냄
// 보내는 줄: DIST,<거리cm 중앙값>,<상태>   50ms마다 (초당 20번)
//   상태: OK / UNSTABLE(값이 흔들림) / NO_ECHO(응답 없음)
// 정수리 높이 = 센서 높이 − 거리 → 계산은 노트북(station.py)이 함 (센서 높이는 config.json)
//
// 배선 (ECHO는 5V라 꼭 분압!)
//   VCC → 5V(VIN)   GND → GND   TRIG → GPIO5
//   ECHO → 1kΩ → GPIO18,  GPIO18 → 2kΩ → GND   (2kΩ 없으면 1kΩ 두 개 직렬)
//
// 보드: ESP32 Dev Module, COM5. 업로드가 Connecting...에서 멈추면 BOOT 버튼 꾹

#include <WiFi.h>
#include <WiFiUdp.h>

// ===== 와이파이 (노트북이랑 같은 핫스팟) =====
const char* WIFI_SSID = "YOUR_HOTSPOT";
const char* WIFI_PASS = "YOUR_PASSWORD";
const int UDP_PORT = 5005;

// ===== 핀 =====
const int TRIG_PIN = 5;
const int ECHO_PIN = 18;

// ===== 측정 설정 =====
const unsigned long SEND_MS = 50;
const unsigned long ECHO_TIMEOUT_US = 30000;  // 약 5m
const float MIN_CM = 2.0;
const float MAX_CM = 400.0;
const int WIN = 7;                // 최근 7개로 중앙값
const float UNSTABLE_CM = 3.0;    // 가운데 5개의 폭이 이보다 크면 흔들림

WiFiUDP udp;
IPAddress target(255, 255, 255, 255);  // 브로드캐스트 (노트북 IP 몰라도 됨)

float window[WIN];
int winCount = 0;
int winPos = 0;
unsigned long lastSendMs = 0;
unsigned long lastWifiTryMs = 0;


// ------------------------------------------------------------ 헬퍼
// 한 번 재기. 실패하면 -1
float readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  unsigned long us = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (us == 0) {
    return -1;
  }
  float cm = us * 0.0343 / 2.0;
  if (cm < MIN_CM || cm > MAX_CM) {
    return -1;
  }
  return cm;
}

// 창 안의 값 정렬 복사본에서 중앙값. 값이 없으면 -1
float windowMedian(float* spread) {
  if (winCount == 0) {
    return -1;
  }
  float s[WIN];
  for (int i = 0; i < winCount; i++) {
    s[i] = window[i];
  }
  for (int i = 1; i < winCount; i++) {     // 삽입 정렬
    float v = s[i];
    int j = i - 1;
    while (j >= 0 && s[j] > v) {
      s[j + 1] = s[j];
      j = j - 1;
    }
    s[j + 1] = v;
  }
  int cut = winCount >= 5 ? 1 : 0;          // 양 끝 1개씩 버리고 폭 계산
  *spread = s[winCount - 1 - cut] - s[cut];
  return s[winCount / 2];
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  lastWifiTryMs = millis();
}


// ------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);
  connectWifi();
  Serial.println("ESP32 SONAR START");
  delay(200);
  readDistanceCm();  // 부팅 직후 첫 값은 버림 (GPIO5 스트래핑 핀)
}

void loop() {
  unsigned long now = millis();
  if (now - lastSendMs < SEND_MS) {
    return;
  }
  lastSendMs = now;

  // 1) 읽기
  float cm = readDistanceCm();
  if (cm > 0) {
    window[winPos] = cm;
    winPos = (winPos + 1) % WIN;
    if (winCount < WIN) {
      winCount = winCount + 1;
    }
  } else {
    winCount = 0;   // 응답이 끊기면 창 비우기
    winPos = 0;
  }
  float spread = 0;
  float med = windowMedian(&spread);
  bool wifiOk = (WiFi.status() == WL_CONNECTED);

  // 2) 분기
  String label;
  if (med < 0) {
    label = "NO_ECHO";
  } else if (winCount < WIN || spread > UNSTABLE_CM) {
    label = "UNSTABLE";
  } else {
    label = "OK";
  }
  if (!wifiOk && now - lastWifiTryMs > 5000) {
    connectWifi();
  }

  // 3) 출력
  Serial.print("DIST,");
  Serial.print(med, 1);
  Serial.print(",");
  Serial.print(label);
  Serial.print(wifiOk ? "  WIFI_OK " : "  WIFI_LOST");
  if (wifiOk) {
    Serial.println(WiFi.localIP());
  } else {
    Serial.println();
  }

  if (wifiOk) {
    udp.beginPacket(target, UDP_PORT);
    udp.print("DIST,");
    udp.print(med, 1);
    udp.print(",");
    udp.print(label);
    udp.endPacket();
  }
}
