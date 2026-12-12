"""
view.py — 분석 화면 (팀·교수님 시연용, 손님은 TFT만 봄)

왼쪽: 카메라 + 마커 + 마디 색 선 + 마디 길이(cm)
오른쪽 패널:
    ① 진행 단계  MARKERS → POSE → SEGMENTS → AI → DECISION
    ② 마디 5개 길이 + 단순 합
    ③ 키: 기준선(단순 합) vs AI 보정, 차이, 지연시간
    ④ 기구 기준별 확률 막대 P(키 OK) — 초록/노랑/빨강, 기준선(0.05 / 0.99) 눈금
    ⑤ 자세 경고, 자동 측정 진행 막대, FPS·초음파
cv2 글자는 한글이 안 나와서 영어로 표시
"""
import cv2
import numpy as np

H = 880             # 창 높이
PW = 560            # 패널 너비
FONT = cv2.FONT_HERSHEY_SIMPLEX

# 색 (BGR)
BG = (32, 32, 32)
WHITE = (235, 235, 235)
GRAY = (130, 130, 130)
DIM = (80, 80, 80)
GREEN = (80, 200, 80)
YELLOW = (0, 210, 255)
ORANGE = (0, 150, 255)
RED = (70, 70, 235)
BLUE = (255, 170, 60)
CALL_COLOR = {"G": GREEN, "O": BLUE, "Y": YELLOW, "R": RED}

SEG_NAMES = ["HEAD", "TORSO", "THIGH", "SHIN", "ANKLE"]
SEG_KEYS = ["seg_head_cm", "seg_torso_cm", "seg_thigh_cm", "seg_shin_cm", "seg_ankle_cm"]
SEG_COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0)]   # measure.py와 같음


def text(img, s, x, y, scale=0.6, color=WHITE, th=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, th, cv2.LINE_AA)


def outlined(img, s, x, y, scale, color, th):
    """밝은 배경 위에서도 보이게 검은 테두리 글자"""
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, (0, 0, 0), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, th, cv2.LINE_AA)


# ================================================================== 카메라 쪽
def draw_camera(img, live, board):
    """원본 해상도 이미지 위에 마커·마디 선·길이 표시"""
    out = img.copy()
    h, w = out.shape[:2]
    k = h / 1000.0                       # 해상도에 맞춰 선·글자 크기
    if board.last_ids is not None:
        cv2.aruco.drawDetectedMarkers(out, board.last_corners, board.last_ids)
    cv2.line(out, (w // 2, 0), (w // 2, h), (90, 90, 90), max(1, int(k)))      # 화면 중앙

    if live and "px" in live:
        p = live["px"]
        ip = lambda q: (int(q[0]), int(q[1]))
        knee = ((p["knees"][0][0] + p["knees"][1][0]) / 2, (p["knees"][0][1] + p["knees"][1][1]) / 2)
        ank = ((p["ankles"][0][0] + p["ankles"][1][0]) / 2, (p["ankles"][0][1] + p["ankles"][1][1]) / 2)
        floor = p.get("floor") or (ank[0], h - 1)        # 실제 바닥점 (마커로 계산). 없으면 화면 아래
        chain = [p["top"], p["neck"], p["pelvis"], knee, ank, floor]
        for i, (a, b) in enumerate(zip(chain, chain[1:])):
            cv2.line(out, ip(a), ip(b), SEG_COLORS[i], max(2, int(6 * k)))
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            outlined(out, f"{live[SEG_KEYS[i]]:.1f}", mx + 12 * k, my, 0.9 * k, SEG_COLORS[i], max(1, int(2 * k)))
        for q in chain[:-1]:
            cv2.circle(out, ip(q), max(3, int(7 * k)), (255, 255, 255), -1)
    elif live:
        outlined(out, live.get("status", ""), 20 * k, 80 * k, 1.4 * k, RED, max(1, int(3 * k)))
    return out


# ================================================================== 패널
def _pipeline(pn, y, stages):
    """stages: [(이름, 색, 아래 글자)] 5개"""
    bw, gap = 96, 14
    x = 12
    for i, (name, col, sub) in enumerate(stages):
        cv2.rectangle(pn, (x, y), (x + bw, y + 40), col, -1 if col not in (DIM,) else 2)
        tc = (20, 20, 20) if col not in (DIM,) else GRAY
        (tw, _), _ = cv2.getTextSize(name, FONT, 0.45, 1)
        text(pn, name, x + (bw - tw) / 2, y + 26, 0.45, tc, 1)
        (sw, _), _ = cv2.getTextSize(sub, FONT, 0.45, 1)
        text(pn, sub, x + (bw - sw) / 2, y + 62, 0.45, col if col != DIM else GRAY, 1)
        if i < len(stages) - 1:
            cv2.arrowedLine(pn, (x + bw + 1, y + 20), (x + bw + gap - 1, y + 20), GRAY, 1, tipLength=0.5)
        x += bw + gap


def _bar(pn, x, y, w, h, p, color, green_p, red_p):
    cv2.rectangle(pn, (x, y), (x + w, y + h), DIM, 1)
    cv2.rectangle(pn, (x + 1, y + 1), (x + 1 + int((w - 2) * max(0.0, min(1.0, p))), y + h - 1), color, -1)
    for t in (red_p, green_p):                                   # 빨강·초록 기준 눈금
        tx = x + int(w * t)
        cv2.line(pn, (tx, y - 3), (tx, y + h + 3), WHITE, 1)


def draw_panel(info):
    pn = np.full((H, PW, 3), BG, np.uint8)
    st = info["state"]
    stc = {"RESULT": GREEN, "HOLD": ORANGE, "MEASURING": YELLOW}.get(st, GRAY)

    # 머리줄
    text(pn, "RIDE CHECK  analysis view", 12, 28, 0.7, WHITE, 2)
    text(pn, f"{info['mode']}", 330, 28, 0.6, BLUE, 2)
    text(pn, st, 440, 28, 0.7, stc, 2)
    if info.get("session"):
        text(pn, info["session"], 12, 50, 0.5, BLUE, 1)

    # ① 진행 단계
    _pipeline(pn, 62, info["stages"])

    # ② 마디
    seg = info["seg"]
    y = 160
    text(pn, f"SEGMENTS (cm)  [{info['seg_src']}]", 12, y, 0.55, GRAY, 1)
    for i, (name, key) in enumerate(zip(SEG_NAMES, SEG_KEYS)):
        yy = y + 24 + i * 24
        cv2.rectangle(pn, (14, yy - 12), (30, yy + 2), SEG_COLORS[i], -1)
        text(pn, f"{i + 1} {name}", 40, yy, 0.55, WHITE, 1)
        v = seg.get(key) if seg else None
        text(pn, f"{v:6.1f}" if v is not None and v > 0 else "    -", 170, yy, 0.6, WHITE, 1)
    raw = seg.get("raw_sum_cm") if seg else None
    cv2.line(pn, (14, y + 136), (260, y + 136), GRAY, 1)
    text(pn, "SUM", 40, y + 160, 0.6, WHITE, 2)
    text(pn, f"{raw:6.1f}" if raw is not None and raw > 0 else "    -", 170, y + 160, 0.7, WHITE, 2)
    # 오른쪽: 실시간 자세 값
    lv = info.get("live") or {}
    if "raw_sum_cm" in lv:
        text(pn, "LIVE POSE", 300, y, 0.55, GRAY, 1)
        rows = [("knee L/R", f"{lv['knee_l']:.0f}/{lv['knee_r']:.0f} deg"),
                ("lean", f"{lv['torso_deg']:.1f} deg"),
                ("head tilt", f"{lv['head_roll_deg']:.1f} deg"),
                ("tiptoe", f"{lv['tiptoe_cm']:.1f} cm"),
                ("off center", f"{lv['offset_cm']:.1f} cm"),
                ("trust", "-" if lv.get("bad_prob", -1) < 0 else f"bad {lv['bad_prob']:.2f}")]
        for i, (a, b) in enumerate(rows):
            text(pn, a, 300, y + 24 + i * 24, 0.5, GRAY, 1)
            text(pn, b, 410, y + 24 + i * 24, 0.5, WHITE, 1)

    # ③ 키 비교
    y = 350
    text(pn, "HEIGHT", 12, y, 0.55, GRAY, 1)
    r = info.get("result")
    if r:
        bc = GREEN if r["base_status"] == "RESULT" else ORANGE
        ac = GREEN if r["status"] == "RESULT" else ORANGE
        text(pn, "BASELINE raw sum", 12, y + 32, 0.55, WHITE, 1)
        text(pn, f"{r['base_cm']:.1f} +-{r['base_err_cm']:.1f}" if r["base_status"] == "RESULT"
             else ("HOLD" if r["base_cm"] < 0 else f"{r['base_cm']:.1f}  HOLD"), 230, y + 32, 0.75, bc, 2)
        text(pn, "AI corrected", 12, y + 68, 0.55, WHITE, 1)
        text(pn, f"{r['cam_cm']:.1f} +-{r['err_cm']:.1f}" if r["status"] == "RESULT"
             else f"HOLD  {r['reason']}", 230, y + 68, 0.75, ac, 2)
        if r["status"] == "RESULT" and r["base_cm"] > 0:
            text(pn, f"AI - raw = {r['cam_cm'] - r['base_cm']:+.1f} cm", 12, y + 98, 0.5, GRAY, 1)
        if r.get("sonar_cm", -1) > 0:
            text(pn, f"sonar {r['sonar_cm']:.1f}", 230, y + 98, 0.5, GRAY, 1)
        text(pn, f"{r['latency_ms']} ms", PW - 90, y + 98, 0.5, YELLOW, 1)      # 지연시간: 결과 옆 작게
    else:
        text(pn, info.get("hint", ""), 12, y + 40, 0.55, GRAY, 1)

    # ④ 확률 막대
    y = 475
    green_p, red_p = info["green_p"], info["red_p"]
    text(pn, f"RIDE LIMITS   P(height OK)   red <= {red_p}   green >= {green_p}", 12, y, 0.48, GRAY, 1)
    rows = info.get("limits") or []
    for i, (label, p, call) in enumerate(rows):
        yy = y + 16 + i * 28
        text(pn, label, 12, yy + 16, 0.5, WHITE, 1)
        _bar(pn, 130, yy, 300, 20, p, CALL_COLOR.get(call, GRAY), green_p, red_p)
        text(pn, f"{p:.2f}", 440, yy + 16, 0.5, WHITE, 1)
        text(pn, call, 500, yy + 17, 0.6, CALL_COLOR.get(call, GRAY), 2)
    if not rows:
        text(pn, "(after measurement)", 130, y + 40, 0.5, DIM, 1)

    # ⑤ 아래: 경고, 자동 진행, 상태
    y = 760
    reasons = info.get("reasons") or []
    if reasons:
        text(pn, " ".join(reasons)[:60], 12, y, 0.5, RED, 1)
    ap = info.get("auto_progress")
    if ap is not None:
        text(pn, info.get("auto_text", ""), 12, y + 28, 0.5, YELLOW if ap > 0 else GRAY, 1)
        cv2.rectangle(pn, (200, y + 16), (PW - 20, y + 32), DIM, 1)
        cv2.rectangle(pn, (201, y + 17), (201 + int((PW - 222) * ap), y + 31), YELLOW, -1)
    for i, line in enumerate(info.get("footer", [])):
        text(pn, line, 12, H - 40 + i * 22, 0.48, GRAY, 1)
    return pn


def compose(cam_img, info):
    s = H / cam_img.shape[0]
    camv = cv2.resize(cam_img, None, fx=s, fy=s)
    return np.hstack([camv, draw_panel(info)])
