// PyroVision — Firmware ESP32 (38 chân CP2102) — chống sụt áp MG996R
// Cổng nối dây: Pan=GPIO18, Tilt=GPIO19 (MG996R, PWM 50Hz), Relay bơm=GPIO25 (CH1)
// Giao thức UART (115200 baud, khớp Feat 7): P<pan>,T<tilt>,F<0|1>\n
// Thư viện cần cài trong Arduino IDE: ESP32Servo (Library Manager)

#include <ESP32Servo.h>
#include <math.h>
#include <stdio.h>

// --- Chân phần cứng & cực tính Relay ---
const int PIN_PAN = 18;
const int PIN_TILT = 19;
const int PIN_RELAY = 25;            // Đề cương = 25 | ignis_esp32 = 26 (kiểm tra đúng dây IN1!)
const bool RELAY_ACTIVE_LOW = false; // Da xac nhan qua Serial Monitor: HIGH=BAT (F1), LOW=TAT (F0/boot/failsafe)
const bool INVERT_PAN = true;        // Đảo chiều trái–phải servo Pan (0 <-> 180, giữ nguyên Home 90)

// --- Giới hạn góc an toàn (lớp bảo vệ thứ 2 trên ESP32) ---
const float PAN_MIN = 0.0f, PAN_MAX = 180.0f;
const float TILT_MIN = 0.0f, TILT_MAX = 150.0f;  // Tránh kịch cữ cứng 180° trên MG996R
const float PAN_HOME = 90.0f, TILT_HOME = 90.0f;

// --- Quay đồng thời Pan + Tilt (nhanh, mượt) ---
const unsigned long STEP_INTERVAL_MS = 20;
const float MAX_STEP_DEG = 3.0f;       // ~150°/giây
const float ARRIVE_DEG = 1.5f;         // Coi như đã tới đích khi lệch <= 1.5°
const unsigned long TIMEOUT_MS = 1500; // Feat 7 gửi heartbeat mỗi 500 ms

Servo servoPan;
Servo servoTilt;

float panCurr = PAN_HOME, tiltCurr = TILT_HOME;
float panTarget = PAN_HOME, tiltTarget = TILT_HOME;
int lastPanWritten = (int)PAN_HOME;
int lastTiltWritten = (int)TILT_HOME;
bool fireWanted = false;
bool pumpOn = false;

unsigned long lastRxMs = 0;
unsigned long lastStepMs = 0;

char lineBuf[48];
size_t lineLen = 0;

static float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

static void setPump(bool on) {
  if (pumpOn == on) return;
  pumpOn = on;
  const int level = RELAY_ACTIVE_LOW ? (on ? LOW : HIGH) : (on ? HIGH : LOW);
  digitalWrite(PIN_RELAY, level);
  Serial.printf("[RELAY] %s (GPIO%d=%s)\n", on ? "ON (bom BAT)" : "OFF (bom TAT)", PIN_RELAY, level == HIGH ? "HIGH" : "LOW");
}

static void writePan(int deg) {
  servoPan.write(INVERT_PAN ? (180 - deg) : deg);
}

static void applyServosDirect() {
  int panOut = (int)lroundf(panTarget);
  int tiltOut = (int)lroundf(tiltTarget);
  panCurr = panTarget;
  tiltCurr = tiltTarget;
  if (panOut != lastPanWritten) {
    writePan(panOut);
    lastPanWritten = panOut;
  }
  if (tiltOut != lastTiltWritten) {
    servoTilt.write(tiltOut);
    lastTiltWritten = tiltOut;
  }
}

static void parseLine(const char* line) {
  float pan = 0.0f, tilt = 0.0f;
  int fire = 0;
  if (sscanf(line, "P%f,T%f,F%d", &pan, &tilt, &fire) != 3) {
    Serial.print(F("[UART] Bo qua goi loi: "));
    Serial.println(line);
    return;
  }
  if (!isfinite(pan) || !isfinite(tilt)) return;
  if (pan < 0.0f || pan > 180.0f || tilt < 0.0f || tilt > 180.0f) return;
  if (fire != 0 && fire != 1) return;

  panTarget = clampf(pan, PAN_MIN, PAN_MAX);
  tiltTarget = clampf(tilt, TILT_MIN, TILT_MAX);
  fireWanted = (fire == 1);
  applyServosDirect();
  setPump(fireWanted);  // Bật/tắt bơm ngay lập tức (không chờ servo tới đích)
  lastRxMs = millis();

  static unsigned long lastLogMs = 0;
  if (lastRxMs - lastLogMs >= 500) {
    lastLogMs = lastRxMs;
    Serial.printf("[RX] Pan=%.1f Tilt=%.1f Fire=%d\n", panTarget, tiltTarget, fire);
  }
}

static void pollSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = '\0';
      if (lineLen > 0) parseLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;  // tràn dòng -> bỏ gói lỗi
    }
  }
}

void setup() {
  // Tắt bơm ngay từ đầu (ghi mức nghỉ trước pinMode để tránh xung kích relay khi boot)
  digitalWrite(PIN_RELAY, RELAY_ACTIVE_LOW ? HIGH : LOW);
  pinMode(PIN_RELAY, OUTPUT);

  Serial.begin(115200);
  Serial.println(F("[INIT] PyroVision ESP32 khoi dong..."));

  // Ghi thẳng góc Home, không nghỉ delay(500) giữa 2 servo
  servoPan.attach(PIN_PAN);
  writePan((int)PAN_HOME);
  servoTilt.attach(PIN_TILT);
  servoTilt.write((int)TILT_HOME);
  Serial.println(F("[INIT] Pan + Tilt OK -> 90"));
  Serial.println(F("[INIT] San sang nhan lenh UART (115200): P<pan>,T<tilt>,F<0|1>"));

  lastRxMs = millis();
}

void loop() {
  pollSerial();

  unsigned long now = millis();
  static bool timedOut = false;
  if (now - lastRxMs > TIMEOUT_MS) {
    if (!timedOut) {
      timedOut = true;
      Serial.println(F("[FAILSAFE] Mat ket noi > 1.5s -> tat bom & ve Home (90, 90)"));
    }
    fireWanted = false;
    setPump(false);
    panTarget = PAN_HOME;
    tiltTarget = TILT_HOME;
    applyServosDirect();
  } else {
    timedOut = false;
  }
}
