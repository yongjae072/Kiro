"""
dataset.py — 데이터 수집 공통 모듈 (3_collect_data.py, station.py --session 이 같이 씀)

저장 위치 (세션마다 파일 따로 → S3 테스트셋을 학습 데이터와 섞지 않음)
    data/<세션>_frames.csv   프레임 1장당 1줄 (모델 B 학습용, 규칙에 걸린 프레임도 저장)
    data/<세션>_bursts.csv   세트(15프레임) 1개당 1줄

사람 1명 분량은 메모리에 모아뒀다가 다음 사람으로 넘어가거나 종료할 때 파일에 씀
(x로 방금 세트를 취소할 수 있게)
"""
import re
import csv, os, statistics, time

import numpy as np

import measure

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# 촬영 프로토콜 (preregistration 8절): (라벨, 횟수) → 1인당 11세트
PROTOCOL = [
    ("A_STRAIGHT", 3),        # 바른 자세, 판에 붙어서
    ("B_10CM", 1),            # 바른 자세, 판에서 10cm
    ("C_KNEE_BENT", 2),       # 무릎 살짝 굽힘
    ("D_LEAN", 1),            # 몸 옆으로 기울임
    ("E_HEAD_TILT", 1),       # 고개 기울임
    ("F_TIPTOE", 1),          # 까치발
    ("G_OFF_CENTER", 1),      # 발자국에서 옆으로 벗어남
    ("H_STRAIGHT_AGAIN", 1),  # 다시 바른 자세
]
SET_LIST = [lab for lab, n in PROTOCOL for _ in range(n)]

TRUE_DIFF_MAX_CM = 0.5      # 측정자 두 명 값 차이가 이보다 크면 다시 재기

META = ["session", "person", "set_no", "set_label", "burst_id", "time",
        "true_h1_cm", "true_h2_cm", "true_cm"]
FRAME_COLS = META + ["frame_idx", "status", "reasons", "hand_up",
                     "height_cm", "sigma_cm", "bad_prob"] + measure.FEATURE_KEYS
BURST_COLS = META + ["n_frames", "n_valid", "n_good", "status", "top_reason",
                     "live_height_cm", "live_sigma_cm", "spread_cm", "raw_median_cm",
                     "sonar_cm", "err_cm", "map", "latency_ms"] + measure.FEATURE_KEYS


def ask_person():
    """콘솔에서 사람 정보 입력. 끝내면 None"""
    while True:
        pid = input("\n사람 ID (팀원 P01~P06 / 외부 E01~E99 / 키 작은 사람 K01~K99, 끝내려면 그냥 엔터): ").strip().upper()
        if not pid:
            return None
        if not re.fullmatch(r"(P0[1-9]|[EK]\d\d)", pid):
            print("  ID 형식이 틀림 → P01 / E01 / K01 처럼 (영어 O 말고 숫자 0)")
            continue
        try:
            h1 = float(input("  정답 키 — 측정자 1 (신발 신은 채, 2회 평균, cm): "))
            h2 = float(input("  정답 키 — 측정자 2 (신발 신은 채, 2회 평균, cm): "))
        except ValueError:
            print("  숫자로 입력해")
            continue
        if abs(h1 - h2) > TRUE_DIFF_MAX_CM:
            print(f"  두 값 차이 {abs(h1 - h2):.1f}cm > {TRUE_DIFF_MAX_CM}cm → 다시 재고 입력해")
            continue
        return {"person": pid, "true_h1_cm": h1, "true_h2_cm": h2,
                "true_cm": round((h1 + h2) / 2, 2)}


def append_rows(path, cols, rows):
    if not rows:
        return
    new = not os.path.exists(path)
    if not new:
        with open(path, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != cols:
            raise SystemExit(f"{os.path.basename(path)} 열 구성이 달라 → 파일 이름 바꾸고 다시 실행")
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


class Recorder:
    def __init__(self, session):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.session = session
        self.frames_path = os.path.join(DATA_DIR, f"{session}_frames.csv")
        self.bursts_path = os.path.join(DATA_DIR, f"{session}_bursts.csv")
        self.person = None
        self.set_no = 0
        self.pending = []          # [(burst_row, [frame_rows])] — 현재 사람 분량

    # --- 상태
    def done(self):
        return self.set_no >= len(SET_LIST)

    def label(self):
        return SET_LIST[self.set_no] if not self.done() else "DONE"

    def status_text(self):
        if self.person is None:
            return f"{self.session}  (no person)"
        return (f"{self.session} {self.person['person']}  "
                f"set {min(self.set_no + 1, len(SET_LIST))}/{len(SET_LIST)}  {self.label()}")

    # --- 사람 바꾸기
    def new_person(self):
        self.flush()
        self.person = ask_person()
        self.set_no = 0
        if self.person:
            print(f"  {self.person['person']} 정답 키 {self.person['true_cm']:.2f}cm — 세트 순서:")
            print("  " + " → ".join(SET_LIST))
        return self.person is not None

    # --- 세트 1개 기록
    def add(self, summary, frames, extra=None):
        if self.person is None or self.done():
            return
        t = time.strftime("%Y-%m-%d %H:%M:%S")
        meta = {"session": self.session, "set_no": self.set_no + 1, "set_label": self.label(),
                "burst_id": f"{self.session}-{self.person['person']}-{self.set_no + 1:02d}-{time.strftime('%H%M%S')}",
                "time": t, **self.person}

        valid = [f for f in frames if "raw_sum_cm" in f]     # 마디 계산까지 된 프레임
        frows = []
        for i, f in enumerate(valid):
            row = dict(meta, frame_idx=i, status=f["status"], reasons="|".join(f["reasons"]),
                       hand_up=int(f["hand_up"]), height_cm=f["height_cm"],
                       sigma_cm=f["sigma_cm"], bad_prob=f["bad_prob"])
            row.update({k: f[k] for k in measure.FEATURE_KEYS})
            frows.append(row)

        brow = dict(meta, n_frames=summary["n_frames"], n_valid=len(valid), n_good=summary["n_good"],
                    status=summary["status"], top_reason=summary.get("top_reason", ""),
                    live_height_cm=summary.get("height_cm", -1), live_sigma_cm=summary.get("sigma_cm", -1),
                    spread_cm=summary.get("spread_cm", -1),
                    raw_median_cm=round(statistics.median([f["raw_sum_cm"] for f in valid]), 2) if valid else -1)
        brow.update({k: -1 for k in ("sonar_cm", "err_cm", "latency_ms")})
        brow["map"] = ""
        if extra:
            brow.update(extra)
        # 특징값: 마디 계산된 프레임 전체 평균 (자세 규칙에 걸린 세트도 학습에 쓸 수 있게)
        for k in measure.FEATURE_KEYS:
            brow[k] = round(float(np.mean([f[k] for f in valid])), 2) if valid else -1

        self.pending.append((brow, frows))
        self.set_no += 1
        print(f"  기록: {meta['set_label']}  유효 프레임 {len(valid)}/{summary['n_frames']}  "
              f"좋은 프레임 {summary['n_good']}  단순 합 {brow['raw_median_cm']}")
        if self.done():
            print("  11세트 끝 → [n] 다음 사람  [x] 마지막 세트 취소")

    def undo(self):
        if not self.pending:
            print("  취소할 세트 없음 (이미 파일에 저장된 사람은 취소 못 함)")
            return
        brow, _ = self.pending.pop()
        self.set_no -= 1
        print(f"  취소: {brow['set_label']} → 다시 측정해")

    def flush(self):
        if not self.pending:
            return
        append_rows(self.bursts_path, BURST_COLS, [b for b, _ in self.pending])
        append_rows(self.frames_path, FRAME_COLS, [r for _, fr in self.pending for r in fr])
        if not self.done():
            print(f"  ⚠ {self.person['person']}: {self.set_no}/{len(SET_LIST)}세트만 저장됨")
        print(f"  저장: {len(self.pending)}세트 → {os.path.basename(self.bursts_path)}")
        self.pending = []


def draw_banner(view, rec):
    """창 아래쪽에 현재 사람·세트 표시 (cv2 글자는 영어만)"""
    import cv2
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, h - 60), (w, h), (255, 255, 255), -1)
    cv2.putText(view, rec.status_text(), (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 0, 0), 2)
