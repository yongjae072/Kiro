"""
station.py — Ride Check Station 통합 프로그램 (노트북용)

카메라 키 측정(measure.py) + 초음파(ESP32, UDP) 교차 확인 + 탑승 판정 + TFT(Uno) 표시

실행
    python station.py              본 실행
    python station.py --no-tft     TFT 없이 (노트북 창만)
    python station.py --no-sonar   초음파 없이 카메라만
    python station.py --tft-test   TFT만 시험 (가짜 결과 보내기)
    python station.py --sonar      초음파 수신만 시험
    python station.py --session S3 잠근 테스트 측정 (사람·세트 기록, data/S3_*.csv)
    python station.py --auto       자동 측정 (발자국 위에서 1초 가만히 → 측정, 내려가면 다시 대기)
                                   데이터 수집(S1~S3)에는 쓰지 않음. 수집 끝난 뒤 시험·60분 무인 실행용

창에서 키
    [스페이스] 측정·재측정   [r] 대기 화면으로   [q] 종료
    (--session 모드) [n] 다음 사람   [x] 방금 세트 취소

판정 (preregistration-2026-12-02)
    P(진짜 키가 기준 안) = Φ((h − L) / σ),  σ = err / 1.645
    P ≥ GREEN_P 초록 / P ≤ RED_P 빨강 / 사이 노랑. 값은 thresholds.json(4_train.py)이 있으면 그걸 씀
    매 측정마다 섀도 기준선(AI 없이 단순 합)도 같은 규칙으로 판정해서 log.csv에 같이 기록

로그
    log.csv       측정 1번당 1줄 (모델·기준선 결과, 지연시간, 특징값)
    loop_log.csv  1초마다 heartbeat + 측정·오류 이벤트 (가동률·오류 계산용)

흐름
    [스페이스] → TFT "재는 중" → 15프레임 측정
    → 자세 불량 / 카메라·초음파 불일치면 HOLD(다시 재 볼게요)
    → 아니면 RESULT + MAP 전송
    → 결과·HOLD 화면은 [스페이스](재측정) 또는 [r](대기)를 누를 때까지 그대로

필요: pip install pyserial  (나머지는 measure.py와 같음)
"""
import argparse, csv, json, os, socket, statistics, sys, threading, time
from collections import deque
from statistics import NormalDist

import cv2

import measure
import dataset
import view

HERE = os.path.dirname(os.path.abspath(__file__))
RIDES_PATH = os.path.join(HERE, "rides.json")
LOG_PATH = os.path.join(HERE, "log.csv")
LOOP_LOG_PATH = os.path.join(HERE, "loop_log.csv")
THRESH_PATH = os.path.join(HERE, "thresholds.json")

# station.py가 쓰는 설정 (config.json에 없으면 자동으로 추가됨)
STATION_DEFAULTS = {
    "tft_port": "auto",          # "COM6" 처럼 직접 써도 됨
    "use_sonar": True,
    "sonar_udp_port": 5005,
    "sonar_height_cm": 155.0,    # 바닥 ~ 센서 앞면(트랜스듀서) 높이. 줄자로 실측!
    "sonar_max_diff_cm": 5.0,    # 카메라 키와 초음파 키가 이보다 다르면 HOLD
}

# ---- 기준값 (직접 기입) ----
MIN_ERR_CM = 1.5           # 오차 최소값
NO_SONAR_EXTRA_CM = 1.0    # 초음파 확인이 없으면 오차를 이만큼 늘림
SONAR_PERSON_MIN_CM = 50   # 정수리가 이보다 높아야 사람으로 봄
SONAR_LOST_SEC = 1.0       # 이 시간 동안 패킷 없으면 SENSOR_LOST
ERR_Z = 1.645              # err = 90% 구간 반폭 → σ = err / 1.645
GREEN_P = 0.99             # 초록 기준 확률 (thresholds.json 있으면 덮어씀)
RED_P = 0.05               # 빨강 기준 확률
HEARTBEAT_SEC = 1.0        # loop_log.csv heartbeat 간격
CAM_RETRY = 5              # 카메라 끊기면 다시 열기 시도 횟수

LIVE_POSE_EVERY = 2        # 실시간 화면: 이 프레임마다 한 번 자세 인식 (느리면 3으로)
# ---- 자동 측정 (--auto) 기준값
AUTO_STILL_SEC = 1.0       # 이 시간 동안 가만히 있으면 측정
AUTO_STILL_CM = 1.5        # 단순 합 흔들림(표준편차)이 이 이하면 "가만히"
AUTO_LEAVE_SEC = 1.5       # 측정 후 사람이 이만큼 안 보이면 다시 대기
AUTO_RETRY_SEC = 3.0       # HOLD 뒤 그대로 서 있으면 이 시간 후 다시 측정
AUTO_RESET_SEC = None      # 결과 뒤 자동 RESET 안 함 → 다음 사람이 서서 측정될 때까지 결과 유지 (숫자 넣으면 그 초 뒤 RESET)

PHI = NormalDist().cdf


# ================================================================== 설정·기구
def load_station_config():
    cfg = measure.load_config()
    changed = False
    for k, v in STATION_DEFAULTS.items():
        if k not in cfg:
            cfg[k] = v
            changed = True
    if changed:
        with open(measure.CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        print("config.json에 station 설정 추가함 → sonar_height_cm 실측값으로 고쳐!")
    return cfg


def load_rides():
    with open(RIDES_PATH, encoding="utf-8") as f:
        rides = json.load(f)
    rides.sort(key=lambda r: r["id"])
    if len(rides) != 17:
        raise SystemExit("rides.json 기구 개수가 17개가 아님")
    return rides


# ================================================================== 판정
def load_thresholds():
    """4_train.py가 검증 데이터(S1·S2)로 정한 확률 기준. 없으면 기본값"""
    global GREEN_P, RED_P
    if os.path.exists(THRESH_PATH):
        with open(THRESH_PATH, encoding="utf-8") as f:
            d = json.load(f)
        GREEN_P, RED_P = float(d["green_p"]), float(d["red_p"])
        print(f"판정 기준 thresholds.json: 초록 ≥ {GREEN_P} / 빨강 ≤ {RED_P}")
    else:
        print(f"판정 기준 기본값: 초록 ≥ {GREEN_P} / 빨강 ≤ {RED_P}")


def prob_within(h, s, lo=None, hi=None):
    """측정 h, 표준편차 s일 때 진짜 키가 [lo, hi] 안에 있을 확률"""
    p_lo = 1.0 if lo is None else PHI((h - lo) / s)
    p_hi = 1.0 if hi is None else PHI((hi - h) / s)
    return max(0.0, p_lo + p_hi - 1.0)


def judge_limit(h, s, lo=None, hi=None, green=None, red=None):
    """G 확실히 됨 / Y 경계(직원 확인) / R 확실히 안 됨"""
    green = GREEN_P if green is None else green
    red = RED_P if red is None else red
    p = prob_within(h, s, lo, hi)
    if p >= green:
        return "G"
    if p <= red:
        return "R"
    return "Y"


def ride_status(r, h, s):
    alone = judge_limit(h, s, r["min"], r.get("max"))
    if alone == "G":
        return "G"
    if "with_guardian" in r:
        comp = judge_limit(h, s, r["with_guardian"], r.get("max"))
        if comp == "G":
            return "O"
        if comp == "Y":
            return "Y"
    return alone


def make_map(rides, h, s):
    return "".join(ride_status(r, h, s) for r in rides)


def limit_rows(rides, h, s):
    """분석 화면 확률 막대: 기구 기준별 (라벨, 확률, 판정)"""
    rows = []
    for L in sorted({r["min"] for r in rides}):
        rows.append((f">= {L}", prob_within(h, s, L), judge_limit(h, s, L)))
    for L in sorted({r["with_guardian"] for r in rides if "with_guardian" in r}):
        c = judge_limit(h, s, L)
        rows.append((f"adult >= {L}", prob_within(h, s, L), "O" if c == "G" else c))
    for M in sorted({r["max"] for r in rides if "max" in r}):
        rows.append((f"<= {M}", prob_within(h, s, None, M), judge_limit(h, s, None, M)))
    return rows


def apply_sonar(h, err, sonar_h, cfg, sonar_on):
    """초음파 교차 확인. (HOLD 이유 또는 "", 고친 err)"""
    if sonar_on and sonar_h > 0:
        diff = abs(h - sonar_h)
        if diff > cfg["sonar_max_diff_cm"]:
            return "CAM_SONAR_MISMATCH", err
        return "", max(err, diff / 2)
    return "", err + NO_SONAR_EXTRA_CM


def shadow_baseline(frames, sonar_h, cfg, sonar_on, rides):
    """섀도 기준선 (AI 없음): 자세 규칙 통과 프레임의 단순 합 중앙값 + 같은 판정 규칙"""
    keep = [f["raw_sum_cm"] for f in frames if "raw_sum_cm" in f
            and not measure.hard_reasons(f) and not measure.rule_reasons(f)]
    out = {"base_status": "HOLD", "base_cm": -1, "base_err_cm": -1, "base_map": ""}
    if len(keep) < measure.MIN_GOOD_FRAMES:
        return out
    h = statistics.median(keep)
    out["base_cm"] = round(h, 2)
    err = max(MIN_ERR_CM, 2 * statistics.pstdev(keep))
    why, err = apply_sonar(h, err, sonar_h, cfg, sonar_on)
    if why:
        return out
    err = round(err, 1)
    out.update({"base_status": "RESULT", "base_err_cm": err, "base_map": make_map(rides, h, err / ERR_Z)})
    return out


# ================================================================== 초음파 수신
class SonarReceiver:
    """ESP32가 보내는 'DIST,거리,상태'를 백그라운드에서 받음"""

    def __init__(self, port, sensor_h):
        self.sensor_h = sensor_h
        self.buf = deque(maxlen=200)
        self.last_rx = 0.0
        self.sender = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("", port))
        self.sock.settimeout(0.5)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                return
            parts = data.decode(errors="ignore").strip().split(",")
            if len(parts) != 3 or parts[0] != "DIST":
                continue
            try:
                dist = float(parts[1])
            except ValueError:
                continue
            now = time.time()
            self.last_rx = now
            self.sender = addr[0]
            self.buf.append((now, dist, parts[2]))

    def alive(self):
        return time.time() - self.last_rx < SONAR_LOST_SEC

    def head_cm(self, window_sec=1.0):
        """최근 window_sec 동안 OK인 값으로 정수리 높이. 없으면 -1"""
        if not self.alive():
            return -1
        t0 = time.time() - window_sec
        ds = [d for (t, d, s) in list(self.buf) if t >= t0 and s == "OK" and d > 0]
        if len(ds) < 3:
            return -1
        head = self.sensor_h - statistics.median(ds)
        if head < SONAR_PERSON_MIN_CM:
            return -1          # 바닥까지 거리 = 사람 없음
        return round(head, 1)

    def status(self):
        if not self.alive():
            return "SENSOR_LOST"
        if not self.buf:
            return "NO_DATA"
        h = self.head_cm(0.5)
        return f"HEAD {h:.1f}cm" if h > 0 else f"EMPTY({self.buf[-1][2]})"


# ================================================================== TFT 시리얼
class Tft:
    def __init__(self, port_setting, enabled=True):
        self.ser = None
        if not enabled:
            print("TFT 사용 안 함 (--no-tft)")
            return
        try:
            import serial  # noqa
            from serial.tools import list_ports  # noqa
        except ImportError:
            raise SystemExit("pyserial 없음 → pip install pyserial")
        self.ser = self._open(port_setting)

    def _try_port(self, dev):
        import serial
        try:
            s = serial.Serial(dev, 115200, timeout=0.2)
        except Exception as ex:
            print(f"  {dev}: 못 엶 ({ex})")
            return None
        time.sleep(2.2)                     # 포트 열면 Uno가 리셋됨
        s.reset_input_buffer()
        for _ in range(3):
            s.write(b"PING\n")
            t0 = time.time()
            while time.time() - t0 < 0.8:
                line = s.readline().decode(errors="ignore").strip()
                if line == "PONG":
                    return s
        s.close()
        print(f"  {dev}: PONG 없음 (TFT 스케치가 아닌 듯)")
        return None

    def _open(self, setting):
        from serial.tools import list_ports
        if setting and setting != "auto":
            s = self._try_port(setting)
            if s is None:
                raise SystemExit(f"{setting}에서 TFT 응답 없음 → 포트 확인")
            print("TFT 연결:", setting)
            return s
        ports = list(list_ports.comports())
        cands = [p for p in ports if "CP210" not in (p.description or "")]  # ESP32 제외
        print("TFT 찾는 중:", ", ".join(f"{p.device}({p.description})" for p in cands) or "포트 없음")
        for p in cands:
            s = self._try_port(p.device)
            if s:
                print("TFT 연결:", p.device)
                return s
        raise SystemExit("TFT Uno를 못 찾음 → USB 연결·업로드 확인, 아니면 --no-tft")

    def send(self, line):
        print("  → TFT", line)
        if self.ser:
            try:
                self.ser.write((line + "\n").encode())
            except Exception as ex:
                print("TFT 전송 실패:", ex)

    def drain(self):
        """Uno가 보낸 줄 읽어서 출력 (ERR 확인용)"""
        if not self.ser:
            return
        try:
            while self.ser.in_waiting:
                line = self.ser.readline().decode(errors="ignore").strip()
                if line.startswith("ERR"):
                    print("  ← TFT", line)
        except Exception:
            pass


# ================================================================== 로그
def write_log(row):
    # 항목이 바뀐 옛 로그는 log_old.csv로 옮기고 새로 시작 (열이 섞이지 않게)
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != list(row.keys()):
            old = os.path.join(HERE, "log_old.csv")
            if os.path.exists(old):
                old = os.path.join(HERE, time.strftime("log_old_%m%d_%H%M%S.csv"))
            os.replace(LOG_PATH, old)
            print("로그 항목이 바뀌어서 옛 로그를", os.path.basename(old), "로 옮김")
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


LOOP_COLS = ["time", "event", "state", "markers", "sonar", "sonar_head_cm", "fps", "detail"]


class LoopLog:
    """loop_log.csv: 1초마다 heartbeat + 이벤트(START, MEASURE, CAM_FAIL, CAM_RECOVERED, STOP)"""

    def __init__(self, sonar):
        self.sonar = sonar
        self.last_hb = 0.0
        self.n_frames = 0
        new = not os.path.exists(LOOP_LOG_PATH)
        self.f = open(LOOP_LOG_PATH, "a", newline="", encoding="utf-8-sig")
        self.w = csv.DictWriter(self.f, fieldnames=LOOP_COLS)
        if new:
            self.w.writeheader()

    def write(self, event, state, markers=-1, detail="", fps=-1):
        s = self.sonar
        self.w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, "state": state,
                         "markers": markers, "sonar": s.status() if s else "OFF",
                         "sonar_head_cm": s.head_cm(0.5) if s else -1, "fps": fps, "detail": detail})
        self.f.flush()

    def tick(self, state, markers):
        """매 프레임 호출. HEARTBEAT_SEC마다 한 줄"""
        self.n_frames += 1
        now = time.time()
        if now - self.last_hb >= HEARTBEAT_SEC:
            fps = round(self.n_frames / (now - self.last_hb), 1) if self.last_hb else -1
            self.write("HEARTBEAT", state, markers, fps=fps)
            self.last_hb, self.n_frames = now, 0

    def close(self):
        self.f.close()


# ================================================================== 초음파 화면 표시
def draw_sonar_box(view, sonar):
    """창 오른쪽 위에 초음파 정수리 높이를 크게 표시"""
    w = view.shape[1]
    x0, y0, x1, y1 = w - 330, 10, w - 10, 110
    if sonar is None:
        line1, line2, color = "SONAR OFF", "", (150, 150, 150)
    elif not sonar.alive():
        line1, line2, color = "SONAR LOST", "check ESP32 / WiFi", (0, 0, 255)
    else:
        h = sonar.head_cm(0.5)
        if h > 0:
            line1, line2, color = f"{h:.1f} cm", "SONAR HEAD", (0, 160, 0)
        else:
            last = sonar.buf[-1][2] if sonar.buf else "-"
            line1, line2, color = "EMPTY", f"SONAR ({last})", (120, 120, 120)
    cv2.rectangle(view, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.rectangle(view, (x0, y0), (x1, y1), color, 3)
    cv2.putText(view, line1, (x0 + 15, y0 + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.putText(view, line2, (x0 + 15, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# ================================================================== 측정 1회
LOG_COLS = ["time", "session", "person", "set_label", "status", "reason",
            "cam_cm", "spread_cm", "sigma_cm", "sonar_cm", "n_good", "err_cm", "sigma_used", "map",
            "latency_ms", "base_status", "base_cm", "base_err_cm", "base_map"] + measure.FEATURE_KEYS


def run_measurement(cap, m, cfg, sonar, tft, rides, rec=None):
    """측정 1번. (state, 화면 문구, log 행) 반환"""
    t0 = time.perf_counter()              # 지연시간 = 측정 시작 → TFT 결과 전송
    tft.send("MEAS")
    imgs, sonar_vals = [], []
    for _ in range(cfg["burst_frames"]):
        ok, fr = cap.read()
        if ok:
            imgs.append(m.prepare(fr))
        if sonar:
            v = sonar.head_cm(0.3)
            if v > 0:
                sonar_vals.append(v)
    summary, frames = m.measure_burst(imgs)
    sonar_h = round(statistics.median(sonar_vals), 1) if len(sonar_vals) >= 3 else -1

    row = {k: -1 for k in LOG_COLS}
    row.update({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": summary["status"],
                "reason": summary.get("top_reason", ""), "cam_cm": summary.get("height_cm", -1),
                "spread_cm": summary.get("spread_cm", -1), "sigma_cm": summary.get("sigma_cm", -1),
                "sonar_cm": sonar_h, "n_good": summary["n_good"], "map": ""})
    if rec is not None and rec.person:
        row.update({"session": rec.session, "person": rec.person["person"], "set_label": rec.label()})
    else:
        row.update({"session": "", "person": "", "set_label": ""})
    # ACDT 분석용: 마디 길이·자세 특징값 (HOLD면 -1)
    for k in measure.FEATURE_KEYS:
        row[k] = summary.get(k, -1)
    # 섀도 기준선: AI 없이 같은 입력으로 판정 (실제 출력엔 안 씀, 기록만)
    row.update(shadow_baseline(frames, sonar_h, cfg, sonar is not None, rides))

    def finish(state, text):
        row["latency_ms"] = round((time.perf_counter() - t0) * 1000)
        write_log(row)
        if rec is not None:
            rec.add(summary, frames, extra={"sonar_cm": sonar_h, "err_cm": row["err_cm"],
                                            "map": row["map"], "latency_ms": row["latency_ms"]})
        return state, f"{text}  [{row['latency_ms']} ms]", row

    # 분기 1: 좋은 프레임 부족 → fail-safe HOLD
    if summary["status"] != "OK":
        row["status"] = "HOLD"
        tft.send("HOLD")
        print(f"HOLD — 좋은 프레임 {summary['n_good']}/{summary['n_frames']}, 주원인 {row['reason']}")
        return finish("HOLD", f"HOLD ({row['reason']})")

    h = summary["height_cm"]
    err = max(MIN_ERR_CM, 2 * summary["spread_cm"])
    if m.ai.h is not None:                  # AI 보정 모델이 있으면 모델 오차 범위(90%)도 반영
        err = max(err, ERR_Z * summary["sigma_cm"])

    # 분기 2: 초음파와 비교
    why, err = apply_sonar(h, err, sonar_h, cfg, sonar is not None)
    if why:
        row["status"], row["reason"] = "HOLD", why
        tft.send("HOLD")
        print(f"HOLD — 카메라 {h:.1f} vs 초음파 {sonar_h:.1f} (차이 {abs(h - sonar_h):.1f}cm)")
        return finish("HOLD", f"HOLD cam {h:.1f} / sonar {sonar_h:.1f}")

    # 분기 3: 결과 (Φ 확률 판정)
    err = round(err, 1)
    sigma = err / ERR_Z
    mp = make_map(rides, h, sigma)
    row.update({"status": "RESULT", "err_cm": err, "sigma_used": round(sigma, 2), "map": mp})
    tft.send(f"RESULT,{int(round(h * 10))},{int(round(err * 10))}")
    tft.send(f"MAP,{mp}")
    names = {c: [r["name"] for r, s in zip(rides, mp) if s == c] for c in "GOYR"}
    print(f"RESULT {h:.1f}cm ±{err:.1f} (σ {sigma:.2f}, 초음파 {sonar_h})")
    print(f"  마디: 머리 {summary['seg_head_cm']:.1f} 몸통 {summary['seg_torso_cm']:.1f} "
          f"허벅지 {summary['seg_thigh_cm']:.1f} 정강이 {summary['seg_shin_cm']:.1f} "
          f"발목 {summary['seg_ankle_cm']:.1f} → 합 {summary['raw_sum_cm']:.1f}")
    print(f"  기준선(AI 없음): {row['base_status']} {row['base_cm']} ±{row['base_err_cm']}  {row['base_map']}")
    print("  탈 수 있음:", ", ".join(names["G"]) or "-")
    print("  보호자와  :", ", ".join(names["O"]) or "-")
    print("  직원 확인 :", ", ".join(names["Y"]) or "-")
    sonar_txt = f"  (sonar {sonar_h:.1f})" if sonar_h > 0 else ""
    return finish("RESULT", f"{h:.1f} cm  +-{err:.1f}{sonar_txt}")


# ================================================================== 자동 측정
class AutoTrigger:
    """카메라 기준 자동 측정: 발자국 위(offset 이내)에서 AUTO_STILL_SEC 동안 가만히 → 측정"""

    def __init__(self):
        self.hist = deque()          # (시각, 단순 합)
        self.armed = True
        self.absent_since = time.time()
        self.t_fired = 0.0

    def update(self, live, now, state):
        """실시간 자세 결과로 갱신. (측정할까, RESET할까, 진행률 0~1, 안내 문구)"""
        present = (live is not None and "raw_sum_cm" in live
                   and live["offset_cm"] <= measure.OFFSET_MAX_CM)
        if present:
            self.absent_since = None
            self.hist.append((now, live["raw_sum_cm"]))
            while self.hist and now - self.hist[0][0] > AUTO_STILL_SEC * 1.2:
                self.hist.popleft()
        else:
            self.hist.clear()
            if self.absent_since is None:
                self.absent_since = now
        absent_for = now - self.absent_since if self.absent_since is not None else 0.0

        # 다시 대기 상태로
        if not self.armed:
            if absent_for >= AUTO_LEAVE_SEC:
                self.armed = True
            elif state == "HOLD" and present and now - self.t_fired >= AUTO_RETRY_SEC:
                self.armed = True
                self.hist.clear()
        reset = (AUTO_RESET_SEC is not None and state in ("RESULT", "HOLD")
                 and absent_for >= AUTO_RESET_SEC)

        if not self.armed:
            return False, reset, 0.0, "AUTO: step off to re-arm"
        if not present:
            return False, reset, 0.0, "AUTO: step on the footprint"
        if len(self.hist) < 3:
            return False, reset, 0.0, "AUTO: hold still..."
        vals = [v for _, v in self.hist]
        if statistics.pstdev(vals) > AUTO_STILL_CM:          # 움직임 → 처음부터
            last = self.hist[-1]
            self.hist.clear()
            self.hist.append(last)
            return False, reset, 0.0, "AUTO: hold still..."
        span = self.hist[-1][0] - self.hist[0][0]
        prog = min(1.0, span / AUTO_STILL_SEC)
        if span >= AUTO_STILL_SEC * 0.9 and len(self.hist) >= 5:
            self.armed = False
            self.t_fired = now
            self.hist.clear()
            return True, False, 1.0, "AUTO: measuring"
        return False, reset, prog, "AUTO: hold still..."


# ================================================================== 카메라 fail-safe
def reopen_camera(cap, cfg):
    """카메라가 끊기면 다시 열기. 실패하면 None"""
    cap.release()
    for i in range(CAM_RETRY):
        time.sleep(1.0)
        try:
            c = measure.open_camera(cfg)
        except SystemExit:
            print(f"  카메라 다시 열기 실패 {i + 1}/{CAM_RETRY}")
            continue
        c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        ok, _ = c.read()
        if ok:
            return c
        c.release()
    return None


# ================================================================== 분석 화면 정보
def stage_info(n_mk, live, m, state, result):
    st = []
    st.append(("MARKERS", view.GREEN if n_mk >= 4 else (view.ORANGE if n_mk >= 2 else view.RED),
               f"{max(n_mk, 0)}/4"))
    s = live.get("status") if live else None
    if s is None or s == "NO_MARKERS":
        st.append(("POSE", view.DIM, "-"))
    elif s == "NO_PERSON":
        st.append(("POSE", view.DIM, "no person"))
    elif s == "TWO_PEOPLE":
        st.append(("POSE", view.RED, "2 people"))
    elif s == "FEET_NOT_VISIBLE":
        st.append(("POSE", view.ORANGE, "no feet"))
    elif s == "POSE_ERROR":
        st.append(("POSE", view.RED, "error"))
    else:
        st.append(("POSE", view.GREEN, "33 joints"))
    if live and "raw_sum_cm" in live:
        st.append(("SEGMENTS", view.GREEN, f"{live['raw_sum_cm']:.1f}"))
    else:
        st.append(("SEGMENTS", view.DIM, "-"))
    a, b = m.ai.h is not None, m.ai.t is not None
    if a or b:
        st.append(("AI", view.GREEN, ("A" if a else "") + (" + B" if a and b else ("B" if b else ""))))
    else:
        st.append(("AI", view.DIM, "raw sum only"))
    if state == "MEASURING":
        st.append(("DECISION", view.YELLOW, "measuring"))
    elif state == "RESULT" and result:
        mp = result["map"]
        st.append(("DECISION", view.GREEN, " ".join(f"{c}{mp.count(c)}" for c in "GOYR" if mp.count(c))))
    elif state == "HOLD":
        st.append(("DECISION", view.ORANGE, "HOLD"))
    else:
        st.append(("DECISION", view.DIM, "-"))
    return st


def build_view(img, live, n_mk, m, state, result, rides, rec, sonar, auto_ui, fps, auto_on):
    info = {"state": state, "mode": "AUTO" if auto_on else "MANUAL",
            "session": rec.status_text() if rec else "",
            "stages": stage_info(n_mk, live, m, state, result),
            "live": live, "green_p": GREEN_P, "red_p": RED_P,
            "reasons": (live or {}).get("reasons", []),
            "hint": "step on the footprint" if auto_on else "press SPACE to measure"}
    if result and state in ("RESULT", "HOLD"):
        info["result"] = result
        if result.get("seg_head_cm", -1) > 0:
            info["seg"], info["seg_src"] = result, "15 frames"
    if "seg" not in info:
        info["seg"], info["seg_src"] = (live if live and "raw_sum_cm" in live else None), "live"
    if result and state == "RESULT":
        info["limits"] = limit_rows(rides, result["cam_cm"], result["sigma_used"])
    if auto_ui is not None:
        info["auto_progress"], info["auto_text"] = auto_ui
    info["footer"] = [
        f"fps {fps:.0f}  |  markers {max(n_mk, 0)}/4  |  sonar {sonar.status() if sonar else 'OFF'}",
        "[space] measure  [r] reset  [q] quit" + ("  [n] next person  [x] undo set" if rec else ""),
    ]
    cam = view.draw_camera(img, live, m.board)
    return view.compose(cam, info)


# ================================================================== 메인 루프
def main_loop(args):
    cfg = load_station_config()
    rides = load_rides()
    load_thresholds()
    sonar = None
    if cfg["use_sonar"] and not args.no_sonar:
        sonar = SonarReceiver(cfg["sonar_udp_port"], cfg["sonar_height_cm"])
        print(f"초음파 수신 대기: UDP {cfg['sonar_udp_port']}, 센서 높이 {cfg['sonar_height_cm']}cm")
    tft = Tft(cfg["tft_port"], enabled=not args.no_tft)
    print("자세 인식 모델 불러오는 중...")
    m = measure.HeightMeasurer(cfg)
    print("AI 모델:", "보정 A 있음" if m.ai.h is not None else "보정 A 없음(단순 합)",
          "/", "신뢰 B 있음" if m.ai.t is not None else "신뢰 B 없음(자세 규칙)")
    cap = measure.open_camera(cfg)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    tft.send("RESET")

    rec = None
    if args.session:
        rec = dataset.Recorder(args.session.upper())
        if not rec.new_person():
            return
    if args.auto and rec:
        print("⚠ --session 기록 중에는 자동 측정 쓰지 말 것 (수집은 스페이스로 통일)")
    auto = AutoTrigger() if args.auto else None
    loop = LoopLog(sonar)

    state = "IDLE"          # IDLE / MEASURING / RESULT / HOLD
    result = None           # 마지막 측정 log 행
    live = None             # 마지막 실시간 자세 결과
    n_mk = -1
    frame_i = 0
    t_frames = deque(maxlen=30)
    loop.write("START", state, detail=f"session={args.session or ''} auto={bool(auto)}")
    print("준비 완료 — [스페이스] 측정  [r] 대기  [q] 종료"
          + ("  [n] 다음 사람  [x] 세트 취소" if rec else "") + ("  (자동 측정 켜짐)" if auto else ""))

    def measure_now(trigger):
        nonlocal state, result
        state = "MEASURING"
        show(build_view(img, live, n_mk, m, state, result, rides, rec, sonar,
                        (1.0, "measuring...") if auto else None, fps, bool(auto)))
        cv2.waitKey(1)
        state, _, result = run_measurement(cap, m, cfg, sonar, tft, rides, rec)
        loop.write("MEASURE", state, n_mk,
                   detail=f"{trigger} {result['status']} {result['cam_cm']} err {result['err_cm']} "
                          f"base {result['base_status']} {result['base_cm']} lat {result['latency_ms']}ms")

    def show(v):
        scale = view.H / v.shape[0]
        cv2.imshow("Ride Check Station", v if scale == 1 else cv2.resize(v, None, fx=scale, fy=scale))

    fps = 0.0
    auto_ui = (0.0, "AUTO: step on the footprint") if auto else None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # fail-safe: 카메라 끊김 → TFT HOLD, 다시 열기 시도
                print("프레임 읽기 실패 → HOLD, 카메라 다시 여는 중")
                loop.write("CAM_FAIL", state, n_mk)
                tft.send("HOLD")
                state = "HOLD"
                cap = reopen_camera(cap, cfg)
                if cap is None:
                    print("카메라 복구 실패 → 종료. camera_index·USB 확인")
                    break
                loop.write("CAM_RECOVERED", state, n_mk)
                continue
            img = m.prepare(frame)
            now = time.time()
            t_frames.append(now)
            fps = (len(t_frames) - 1) / (t_frames[-1] - t_frames[0]) if len(t_frames) > 1 and t_frames[-1] > t_frames[0] else 0.0

            # 1) 읽기: 실시간 자세 인식 (LIVE_POSE_EVERY 프레임마다)
            frame_i += 1
            new_live = frame_i % LIVE_POSE_EVERY == 0
            if new_live:
                live = m.measure_frame(img)
                n_mk = m.board.n_seen
            loop.tick(state, n_mk)

            fire = reset = False
            if auto and new_live:            # 자동 측정 판단은 새 자세 결과가 나온 프레임에서만
                fire, reset, prog, msg = auto.update(live, now, state)
                auto_ui = (prog, msg)

            show(build_view(img, live, n_mk, m, state, result, rides, rec, sonar, auto_ui, fps, bool(auto)))
            key = cv2.waitKey(1) & 0xFF
            tft.drain()

            # 2) 분기
            if key in (ord("q"), 27):          # q 또는 Esc (한글 입력 상태에서도 Esc는 먹음)
                break
            elif key in (ord("r"), 8) or reset:  # r 또는 Backspace
                state, result = "IDLE", None
                tft.send("RESET")
                if reset:
                    loop.write("AUTO_RESET", state, n_mk)
            elif key == ord("n") and rec:
                if not rec.new_person():
                    break
            elif key == ord("x") and rec:
                rec.undo()
            elif key == ord(" ") or fire:
                if rec and rec.done():
                    print("  이 사람은 11세트 끝 → [n] 다음 사람 (지금 측정은 기록 안 됨)")
                if fire:
                    loop.write("AUTO_TRIGGER", state, n_mk)
                measure_now("AUTO" if fire else "SPACE")
    finally:
        if rec:
            rec.flush()
        loop.write("STOP", state, n_mk)
        loop.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        tft.send("RESET")


# ================================================================== 시험 모드
def tft_test(args):
    cfg = load_station_config()
    rides = load_rides()
    tft = Tft(cfg["tft_port"])
    for h in (112.4, 97.0, 131.5):
        e = 1.2
        tft.send("MEAS"); time.sleep(2)
        tft.send(f"RESULT,{int(h * 10)},{int(e * 10)}")
        tft.send(f"MAP,{make_map(rides, h, e / ERR_Z)}")
        time.sleep(10)
        tft.drain()
    tft.send("HOLD"); time.sleep(3)
    tft.send("RESET")
    print("TFT 시험 끝")


def sonar_test(args):
    cfg = load_station_config()
    s = SonarReceiver(cfg["sonar_udp_port"], cfg["sonar_height_cm"])
    print(f"UDP {cfg['sonar_udp_port']} 수신 대기 (Ctrl+C 종료). 센서 높이 {cfg['sonar_height_cm']}cm")
    while True:
        time.sleep(0.5)
        last = s.buf[-1] if s.buf else None
        print(f"{s.status():<20} 보낸 곳 {s.sender}  마지막 {last}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tft", action="store_true")
    ap.add_argument("--no-sonar", action="store_true")
    ap.add_argument("--tft-test", action="store_true")
    ap.add_argument("--sonar", action="store_true")
    ap.add_argument("--session", default="", help="S3 등: 사람·세트 기록 모드")
    ap.add_argument("--auto", action="store_true", help="카메라 자동 측정 (수집 끝난 뒤 시험용)")
    a = ap.parse_args()
    if a.tft_test:
        tft_test(a)
    elif a.sonar:
        sonar_test(a)
    else:
        main_loop(a)
