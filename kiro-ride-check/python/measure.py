"""
measure.py — 관절 분절 합산 방식 키 측정 공통 모듈 (11/30 버전)

방식:
    1) MediaPipe 자세 인식으로 관절 33개 + 사람 윤곽(마스크) 검출
    2) 배경판 ArUco 마커 4개로 이미지 픽셀 → 배경판 위 cm 변환 (매 프레임)
    3) 몸을 5마디로 나눠 길이 합산
         ① 머리   정수리 → 목(양 어깨 중점)
         ② 몸통   목 → 골반(양 엉덩이 중점)
         ③ 허벅지 엉덩이 → 무릎   (3D 좌표로 원근 단축 보정)
         ④ 정강이 무릎 → 발목     (3D 좌표로 원근 단축 보정)
         ⑤ 발목 높이  발목 → 바닥
    4) AI 보정 모델(height_model.joblib)이 있으면 마디 길이 → 실제 키 + 오차 범위
       없으면 단순 합(raw_sum_cm)을 그대로 씀
    5) 신뢰 판정 모델(trust_model.joblib)이 있으면 "못 믿을 프레임" 확률로 거름
       없으면 아래 자세 규칙(임계값)으로 거름

혼자 실행:
    python measure.py              웹캠 실시간 테스트  [스페이스] 15프레임 측정  [q] 종료
    python measure.py --markers    인쇄용 마커 PNG 4장 만들기 (marker_0.png ~ marker_3.png)

필요 파일 (같은 폴더):
    config.json                 없으면 기본값으로 자동 생성 → 마커 위치 실측값으로 고칠 것
    pose_landmarker_full.task   없으면 처음 실행 때 자동 다운로드
    camera_params.npz           (선택) 렌즈 왜곡 보정값
    height_model.joblib         (선택) 4_train.py가 만드는 키 보정 모델
    trust_model.joblib          (선택) 4_train.py가 만드는 신뢰 판정 모델
"""
import json, math, os, statistics, sys, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

DEFAULT_CONFIG = {
    "camera_index": 0,
    "rotate": "cw",                 # 웹캠 세로 설치면 "cw"/"ccw", 가로면 "none"
    "model_path": "pose_landmarker_full.task",
    "calib_path": "camera_params.npz",
    "height_model_path": "height_model.joblib",
    "trust_model_path": "trust_model.joblib",
    "burst_frames": 15,
    # ---- 배경판 마커 (줄자로 실측해서 고칠 것!) ----
    # 마커 중심 위치 [x_cm, y_cm]  x = 발자국 중심에서 오른쪽(+), y = 바닥에서 높이
    "marker_size_cm": 10.0,         # 인쇄된 검은 사각형 한 변 길이
    "markers": {
        "0": [-30.0, 40.0],
        "1": [30.0, 40.0],
        "2": [-30.0, 150.0],
        "3": [30.0, 150.0],
    },
    "footprint_x_cm": 0.0,          # 발자국 중심 x (보통 0)
    # ---- 원근 보정 (사람은 판보다 카메라 쪽에 있어서 크게 찍힘) — 줄자로 실측, null이면 보정 안 함 ----
    "camera_height_cm": None,       # 바닥 ~ 렌즈 중심 높이
    "camera_distance_cm": None,     # 렌즈 ~ 배경판까지 수평 거리
    "body_offset_cm": 10.0,         # 몸 가운데 면이 판에서 앞으로 나온 거리 (나머지 오차는 AI 보정)
}

# ---- 규칙 기준값 (AI 신뢰 모델 학습 전 초기값, 임계값 직접 기입) ----
# 분절 방식은 살짝 굽힌 자세도 잴 수 있어서 기존보다 기준을 느슨하게 둠
KNEE_MIN_DEG = 150.0        # 이보다 많이 굽히면 무릎 굽힘 (기존 170)
TORSO_MAX_DEG = 15.0        # 몸통 기울기 (기존 5)
HEAD_ROLL_MAX_DEG = 12.0    # 고개 좌우 기울기 (기존 8)
TIPTOE_MAX_CM = 99.0        # 까치발 — 12/04 데이터에서 바른 자세도 8~12cm로 나와 구분 불가 → 규칙에서 사실상 끔 (AI 신뢰 모델이 판단)
HEAD_DIFF_MAX_CM = 5.0      # 윤곽 정수리 vs 얼굴 기반 정수리 차이 (머리 위 물체)
OFFSET_MAX_CM = 12.0        # 발자국에서 좌우로 벗어난 거리
DRIFT_MAX_CM = 2.0          # 잠근 마커 기준과 지금 마커 위치가 이보다 다르면 카메라가 움직인 것
LR_DIFF_MAX_CM = 4.0        # 좌우 다리 마디 길이 차이 (관절 검출 흔들림)
VIS_MIN = 0.6               # 랜드마크 신뢰도 최소값
MIN_GOOD_FRAMES = 5         # 좋은 프레임이 이보다 적으면 보류
TRUST_BAD_MAX = 0.5         # 신뢰 모델의 "오차 클 확률"이 이보다 크면 버림
HEAD_K = 1.9                # 얼굴 기반 정수리 = 눈 - HEAD_K × (입 - 눈)

# MediaPipe Pose 랜드마크 번호
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, MOUTH_L, MOUTH_R = 0, 2, 5, 7, 8, 9, 10
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24
L_KNEE, R_KNEE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE = 25, 26, 27, 28, 29, 30, 31, 32

# AI 모델 입력 순서 (3_collect_data.py, 4_train.py도 이 목록을 그대로 씀)
FEATURE_KEYS = [
    "seg_head_cm", "seg_torso_cm", "seg_thigh_cm", "seg_shin_cm", "seg_ankle_cm",
    "raw_sum_cm", "direct_top_cm", "head_face_top_cm",
    "thigh_lr_diff_cm", "shin_lr_diff_cm", "foreshort_thigh", "foreshort_shin",
    "knee_l", "knee_r", "torso_deg", "head_roll_deg", "tiptoe_cm",
    "offset_cm", "head_diff_cm", "min_vis",
]


# ------------------------------------------------------------------ 설정
def load_config():
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2, ensure_ascii=False)
        print("config.json 새로 만듦 → markers 위치, marker_size_cm 실측값으로 고쳐!")
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    for k, v in DEFAULT_CONFIG.items():
        cfg.setdefault(k, v)
    return cfg


def ensure_model(path):
    if not os.path.exists(path):
        print("자세 인식 모델 다운로드 중...")
        urllib.request.urlretrieve(MODEL_URL, path)
        print("다운로드 완료:", path)


# ------------------------------------------------------------------ 기하 계산
def angle_deg(a, b, c):
    """b에서 a, c로 가는 두 벡터 사이 각도. 실패 시 -1"""
    v1 = np.array(a) - np.array(b)
    v2 = np.array(c) - np.array(b)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return -1.0
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1, 1)))


def dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def mid(a, b):
    return tuple((np.array(a) + np.array(b)) / 2)


def mask_head_top(mask, x_center, half_width, y_limit):
    """사람 윤곽에서 머리 폭 범위 안의 가장 높은 지점(행 번호). 실패 시 -1"""
    h, w = mask.shape
    x0, x1 = max(0, int(x_center - half_width)), min(w, int(x_center + half_width))
    if x1 - x0 < 3:
        return -1
    band = mask[: int(y_limit), x0:x1] > 0.5
    tops = []
    for col in band.T:
        rows = np.flatnonzero(col)
        if rows.size:
            tops.append(rows[0])
    if len(tops) < (x1 - x0) * 0.3:
        return -1
    return float(np.percentile(tops, 10))   # 튀는 픽셀 몇 개는 무시


# ------------------------------------------------------------------ 거르기 규칙
# station.py(섀도 기준선)와 4_train.py(오프라인 평가)도 같은 함수를 씀
def hard_reasons(f):
    """모델 유무와 상관없이 항상 거르는 것"""
    r = []
    if f["hand_up"]:                                     r.append("HAND_ABOVE_HEAD")
    if f["head_diff_cm"] > HEAD_DIFF_MAX_CM:             r.append("OBJECT_ON_HEAD")
    if f["offset_cm"] > OFFSET_MAX_CM:                   r.append("OFF_CENTER")
    return r


def rule_reasons(f):
    """신뢰 모델(B)이 없을 때 쓰는 자세 규칙"""
    r = []
    if f["min_vis"] < VIS_MIN:                           r.append("LOW_VISIBILITY")
    if min(f["knee_l"], f["knee_r"]) < KNEE_MIN_DEG:     r.append("KNEES_BENT")
    if f["torso_deg"] > TORSO_MAX_DEG:                   r.append("LEANING")
    if f["head_roll_deg"] > HEAD_ROLL_MAX_DEG:           r.append("HEAD_TILTED")
    if f["tiptoe_cm"] > TIPTOE_MAX_CM:                   r.append("TIPTOE")
    if max(f["thigh_lr_diff_cm"], f["shin_lr_diff_cm"]) > LR_DIFF_MAX_CM:
        r.append("JOINT_UNSTABLE")
    return r


# ------------------------------------------------------------------ 마커 → cm 변환
class BoardMapper:
    """배경판 ArUco 마커로 이미지 픽셀 → 배경판 위 (x_cm, y_cm) 변환"""

    def __init__(self, cfg):
        self.size = cfg["marker_size_cm"]
        self.markers = {int(k): v for k, v in cfg["markers"].items()}
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        self.H = None            # 마지막으로 성공한 변환 (카메라 고정이라 잠깐 가려져도 재사용)
        self.n_seen = 0
        self.drift_cm = 0.0      # 잠근 변환과 지금 보이는 마커 위치 차이 (cm). 크면 카메라가 움직인 것
        self.last_corners, self.last_ids = [], None

    def board_corners(self, mid_id):
        """마커 네 모서리의 배경판 좌표 (ArUco 순서: 왼위, 오위, 오아래, 왼아래)"""
        cx, cy = self.markers[mid_id]
        s = self.size / 2
        return [(cx - s, cy + s), (cx + s, cy + s), (cx + s, cy - s), (cx - s, cy - s)]

    def update(self, img):
        """
        마커 찾아서 변환 갱신. 보인 마커 개수 반환.
        카메라는 고정이라, 마커 4개가 다 보일 때만 변환을 새로 계산하고 그대로 잠가 둠.
        사람이 어깨·팔로 마커를 가려도 잠근 변환을 계속 씀 (가려진 채로 계산하면 크게 틀림).
        잠근 뒤엔 보이는 마커로 카메라가 움직였는지(drift_cm)만 확인.
        """
        corners, ids, _ = self.detector.detectMarkers(img)
        self.last_corners, self.last_ids = corners, ids
        if ids is None:
            self.n_seen = 0
            return 0
        src, dst = [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in self.markers:
                src += c.reshape(4, 2).tolist()
                dst += self.board_corners(int(i))
        self.n_seen = len(src) // 4
        if self.n_seen == len(self.markers):          # 4개 다 보일 때만 새로 계산
            H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 1.0)
            if H is not None:
                self.H = H
                self.drift_cm = 0.0
        elif self.H is not None and self.n_seen >= 1:  # 일부만 보임 → 잠근 변환이 아직 맞는지 확인
            p = cv2.perspectiveTransform(np.float32([src]), self.H)[0]
            self.drift_cm = float(np.max(np.linalg.norm(p - np.float32(dst), axis=1)))
        return self.n_seen

    def to_px(self, cm):
        """배경판 (x_cm, y_cm) → 이미지 점. 변환 없으면 None (화면 표시용)"""
        if self.H is None:
            return None
        p = cv2.perspectiveTransform(np.float32([[cm]]), np.linalg.inv(self.H))[0][0]
        return float(p[0]), float(p[1])

    def to_cm(self, pt):
        """이미지 점 (x_px, y_px) → (x_cm, y_cm). 변환 없으면 None"""
        if self.H is None:
            return None
        p = cv2.perspectiveTransform(np.float32([[pt]]), self.H)[0][0]
        return float(p[0]), float(p[1])


# ------------------------------------------------------------------ AI 모델 (선택)
class HeightModel:
    """
    4_train.py가 저장한 모델을 불러서 씀. 파일이 없으면 단순 합으로 대체.
    height_model.joblib = {"mid": 회귀, "lo": 5% 분위, "hi": 95% 분위, "features": [...]}
    trust_model.joblib  = {"clf": 분류기, "features": [...]}  (1 = 오차 1.5cm 초과)
    """

    def __init__(self, cfg):
        self.h = self.t = None
        try:
            import joblib
            hp = os.path.join(HERE, cfg["height_model_path"])
            tp = os.path.join(HERE, cfg["trust_model_path"])
            if os.path.exists(hp):
                self.h = joblib.load(hp)
            if os.path.exists(tp):
                self.t = joblib.load(tp)
        except ImportError:
            pass

    @staticmethod
    def vec(f, keys):
        return np.array([[f.get(k, 0.0) for k in keys]], dtype=float)

    def predict_height(self, f):
        """(키, σ) 반환. 모델 없으면 (단순 합, -1)"""
        if self.h is None:
            return f["raw_sum_cm"], -1.0
        x = self.vec(f, self.h["features"])
        # target "residual" = 모델이 보정량(실제 키 − 단순 합)을 예측 → 단순 합에 더함
        base = f["raw_sum_cm"] if self.h.get("target") == "residual" else 0.0
        mid_ = base + float(self.h["mid"].predict(x)[0])
        lo = base + float(self.h["lo"].predict(x)[0])
        hi = base + float(self.h["hi"].predict(x)[0])
        sigma = max((hi - lo) / (2 * 1.645), 0.3)   # 5~95% 구간 → 표준편차
        return mid_, sigma

    def bad_prob(self, f):
        """이 프레임 오차가 클 확률. 모델 없으면 -1"""
        if self.t is None:
            return -1.0
        return float(self.t["clf"].predict_proba(self.vec(f, self.t["features"]))[0][1])


# ------------------------------------------------------------------ 측정기
class HeightMeasurer:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        model = os.path.join(HERE, self.cfg["model_path"])
        ensure_model(model)
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=3,                       # 여러 명 중 발자국 위 사람 고르기용
            output_segmentation_masks=True,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.board = BoardMapper(self.cfg)
        self.ai = HeightModel(self.cfg)
        self.calib = None
        cp = os.path.join(HERE, self.cfg["calib_path"])
        if os.path.exists(cp):
            d = np.load(cp)
            self.calib = (d["K"], d["dist"])

    # --- 카메라 원본 → 측정용 이미지 (왜곡 보정 후 세로 회전)
    def prepare(self, frame):
        if self.calib is not None:
            frame = cv2.undistort(frame, *self.calib)
        r = self.cfg["rotate"]
        if r == "cw":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif r == "ccw":
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    # --- 여러 명 중 잴 사람 고르기
    def pick_person(self, res, w, h):
        """
        발목 가운데가 발자국 중심(footprint_x_cm)에 가장 가까운 사람의 번호.
        "가장 작은 사람"으로 고르면 쪼그려 앉은 보호자·뒤쪽 멀리 있는 사람이 뽑힐 수 있어서 위치로 고름.
        두 번째 사람도 발자국 위(OFFSET_MAX_CM 안)에 있으면 -1 (둘이 겹쳐 섬)
        """
        if len(res.pose_landmarks) == 1:
            return 0
        fx = self.cfg["footprint_x_cm"]
        d = []
        for j, lm in enumerate(res.pose_landmarks):
            a = self.board.to_cm(((lm[L_ANK].x + lm[R_ANK].x) / 2 * w, (lm[L_ANK].y + lm[R_ANK].y) / 2 * h))
            d.append((abs(a[0] - fx) if a else 1e9, j))
        d.sort()
        if d[1][0] < OFFSET_MAX_CM:
            return -1
        return d[0][1]

    # --- 원근 보정: 판 위 좌표 → 판보다 body_offset_cm 앞에 있는 몸 위치 좌표
    def to_body_cm(self, p):
        """
        카메라 → 몸 → 판으로 이어지는 직선에서, 판에 찍힌 점을 몸 위치로 되돌림.
        y_몸 = Hc + (y_판 − Hc) × (D − d) / D   (x도 같은 비율, 카메라는 x = 0 정면)
        Hc 렌즈 높이, D 렌즈~판 거리, d 몸이 판에서 나온 거리. 실측값 없으면 그대로 반환
        """
        hc, dd = self.cfg.get("camera_height_cm"), self.cfg.get("camera_distance_cm")
        if p is None or hc is None or not dd:
            return p
        k = (dd - self.cfg.get("body_offset_cm", 0.0)) / dd
        return p[0] * k, hc + (p[1] - hc) * k

    def body_to_board_cm(self, p):
        """to_body_cm의 반대 (화면 표시용)"""
        hc, dd = self.cfg.get("camera_height_cm"), self.cfg.get("camera_distance_cm")
        if hc is None or not dd:
            return p
        k = (dd - self.cfg.get("body_offset_cm", 0.0)) / dd
        return p[0] / k, hc + (p[1] - hc) / k

    # --- 프레임 한 장 측정
    def measure_frame(self, img):
        """img: prepare()를 거친 BGR 이미지. 결과 dict 반환 (실패 시 status만 채움)"""
        h, w = img.shape[:2]
        out = {"status": "OK", "reasons": []}

        # 0) 마커로 cm 변환 갱신
        self.board.update(img)
        if self.board.H is None:             # 아직 마커 4개를 한 번도 다 못 봄 → 사람 비키고 4개 보이게
            out["status"] = "NO_MARKERS"
            return out

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks:
            out["status"] = "NO_PERSON"
            return out
        # 여러 명이면 발자국 위에 선 사람만 잼 (보호자가 옆에 있어도 OK)
        idx = self.pick_person(res, w, h)
        if idx < 0:                          # 발자국 위에 두 명 이상 → 누굴 재는지 모름
            out["status"] = "TWO_PEOPLE"
            return out
        out["n_people"] = len(res.pose_landmarks)

        lm = res.pose_landmarks[idx]
        wl = res.pose_world_landmarks[idx]                     # 3D 좌표 (m, 골반 중심 기준)
        P = lambda i: (lm[i].x * w, lm[i].y * h)               # 이미지 픽셀
        C = lambda pt: self.to_body_cm(self.board.to_cm(pt))  # 픽셀 → 배경판 cm → 몸 위치 cm (원근 보정)
        W = lambda i: (wl[i].x, wl[i].y, wl[i].z)              # 3D (m)
        vis = lambda i: (lm[i].visibility or 0.0)

        legs = (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)
        if min(vis(i) for i in legs) < VIS_MIN * 0.7:
            out["status"] = "FEET_NOT_VISIBLE"
            return out

        # 1) 정수리: (A) 윤곽 최상단 (B) 얼굴 기반 추정 → cm
        eye_y = (P(L_EYE)[1] + P(R_EYE)[1]) / 2
        mouth_y = (P(MOUTH_L)[1] + P(MOUTH_R)[1]) / 2
        nose_x = P(NOSE)[0]
        y_face = eye_y - HEAD_K * (mouth_y - eye_y)
        ear_w = abs(P(L_EAR)[0] - P(R_EAR)[0])
        y_mask = -1
        if res.segmentation_masks:
            mask = np.squeeze(res.segmentation_masks[min(idx, len(res.segmentation_masks) - 1)].numpy_view())
            y_mask = mask_head_top(mask, nose_x, max(ear_w * 0.5, 10), eye_y)
        top_px = (nose_x, y_mask if y_mask > 0 else y_face)
        top = C(top_px)
        top_face = C((nose_x, y_face))

        # 2) 관절 → cm (배경판 평면)
        neck = C(mid(P(L_SH), P(R_SH)))
        pelvis = C(mid(P(L_HIP), P(R_HIP)))
        hip_l, hip_r = C(P(L_HIP)), C(P(R_HIP))
        knee_l_c, knee_r_c = C(P(L_KNEE)), C(P(R_KNEE))
        ank_l, ank_r = C(P(L_ANK)), C(P(R_ANK))

        # 3) 마디 길이 (2D, cm)
        head2 = dist(top, neck)
        torso2 = dist(neck, pelvis)
        thigh2_l, thigh2_r = dist(hip_l, knee_l_c), dist(hip_r, knee_r_c)
        shin2_l, shin2_r = dist(knee_l_c, ank_l), dist(knee_r_c, ank_r)
        ankle_h = (ank_l[1] + ank_r[1]) / 2                    # 발목 높이 = 바닥(y=0)에서

        # 4) 다리 마디는 3D 길이로 원근 단축 보정
        #    3D 좌표는 크기가 부정확 → 몸통(정면이라 단축 거의 없음)의 2D cm / 3D m 비율로 스케일
        torso3 = dist(mid(W(L_SH), W(R_SH)), mid(W(L_HIP), W(R_HIP)))
        if torso3 <= 0:
            out["status"] = "POSE_ERROR"
            return out
        scale = torso2 / torso3                                # cm per m
        thigh3_l = dist(W(L_HIP), W(L_KNEE)) * scale
        thigh3_r = dist(W(R_HIP), W(R_KNEE)) * scale
        shin3_l = dist(W(L_KNEE), W(L_ANK)) * scale
        shin3_r = dist(W(R_KNEE), W(R_ANK)) * scale
        thigh = (thigh3_l + thigh3_r) / 2
        shin = (shin3_l + shin3_r) / 2

        raw_sum = head2 + torso2 + thigh + shin + ankle_h

        # 5) 자세 특징값
        knee_l = angle_deg(W(L_HIP), W(L_KNEE), W(L_ANK))     # 3D 무릎 각도
        knee_r = angle_deg(W(R_HIP), W(R_KNEE), W(R_ANK))
        torso_deg = abs(math.degrees(math.atan2(neck[0] - pelvis[0], neck[1] - pelvis[1])))
        roll = abs(math.degrees(math.atan2(P(L_EAR)[1] - P(R_EAR)[1], P(L_EAR)[0] - P(R_EAR)[0] or 1e-6)))
        roll = min(roll, 180 - roll)
        heel_y = [C(P(i))[1] for i in (L_HEEL, R_HEEL)]
        toe_y = [C(P(i))[1] for i in (L_TOE, R_TOE)]
        tiptoe = max(heel_y[0] - toe_y[0], heel_y[1] - toe_y[1])   # 뒤꿈치가 발끝보다 높으면 +
        foot_x = (ank_l[0] + ank_r[0]) / 2
        offset = abs(foot_x - self.cfg["footprint_x_cm"])
        head_diff = abs(top[1] - top_face[1]) if y_mask > 0 else -1
        wrist_top = max(C(P(L_WR))[1], C(P(R_WR))[1])
        min_vis = min(vis(i) for i in (NOSE, L_SH, R_SH) + legs)

        f = {
            "seg_head_cm": head2, "seg_torso_cm": torso2,
            "seg_thigh_cm": thigh, "seg_shin_cm": shin, "seg_ankle_cm": ankle_h,
            "raw_sum_cm": raw_sum,
            "direct_top_cm": top[1],                 # 배경판에서 정수리 높이 (비교용)
            "head_face_top_cm": top_face[1],
            "thigh_lr_diff_cm": abs(thigh3_l - thigh3_r),
            "shin_lr_diff_cm": abs(shin3_l - shin3_r),
            "foreshort_thigh": ((thigh2_l + thigh2_r) / 2) / max(thigh, 1e-6),  # 1보다 작으면 단축됨
            "foreshort_shin": ((shin2_l + shin2_r) / 2) / max(shin, 1e-6),
            "knee_l": knee_l, "knee_r": knee_r, "torso_deg": torso_deg,
            "head_roll_deg": roll, "tiptoe_cm": tiptoe, "offset_cm": offset,
            "head_diff_cm": head_diff, "min_vis": min_vis,
        }
        f = {k: round(float(v), 2) for k, v in f.items()}

        # 6) AI: 키 보정 + 신뢰 판정
        hgt, sigma = self.ai.predict_height(f)
        bad_p = self.ai.bad_prob(f)
        out.update(f)
        out.update({
            "height_cm": round(hgt, 2), "sigma_cm": round(sigma, 2),
            "bad_prob": round(bad_p, 3),
            "hand_up": wrist_top > top[1] - 5,
            # 화면 표시용 픽셀 점
            "px": {"top": top_px, "neck": mid(P(L_SH), P(R_SH)), "pelvis": mid(P(L_HIP), P(R_HIP)),
                   "knees": (P(L_KNEE), P(R_KNEE)), "ankles": (P(L_ANK), P(R_ANK)),
                   # 발목 바로 아래 실제 바닥(0cm) 위치 — ⑤ 발목 높이 선을 여기까지만 그림
                   "floor": self.board.to_px(self.body_to_board_cm(((ank_l[0] + ank_r[0]) / 2, 0.0)))},
        })

        # 7) 거르기: 신뢰 모델이 있으면 그걸로, 없으면 규칙으로 (상태 라벨은 대문자)
        r = out["reasons"]
        r += hard_reasons(out)
        if self.board.drift_cm > DRIFT_MAX_CM:              r.append("CAMERA_MOVED")
        if bad_p >= 0:
            if bad_p > TRUST_BAD_MAX:                        r.append("AI_LOW_TRUST")
        else:
            r += rule_reasons(out)
        if r:
            out["status"] = "BAD_POSTURE"
        return out

    # --- 여러 프레임 → 최종 키
    def measure_burst(self, imgs):
        frames = [self.measure_frame(im) for im in imgs]
        good = [f for f in frames if f["status"] == "OK"]
        all_reasons = [x for f in frames for x in (f["reasons"] or [f["status"]])]
        summary = {
            "n_frames": len(frames), "n_good": len(good),
            "top_reason": max(set(all_reasons), key=all_reasons.count) if all_reasons else "",
        }
        if len(good) < MIN_GOOD_FRAMES:
            summary["status"] = "HOLD"
            return summary, frames
        hs = [f["height_cm"] for f in good]
        spread = statistics.pstdev(hs)
        sig = [f["sigma_cm"] for f in good if f["sigma_cm"] > 0]
        summary.update({
            "status": "OK",
            "height_cm": round(statistics.median(hs), 2),
            "spread_cm": round(spread, 2),
            # 모델 σ가 있으면 그걸, 없으면 프레임 간 흩어짐을 오차로 씀
            "sigma_cm": round(statistics.median(sig), 2) if sig else round(max(spread, 1.0), 2),
        })
        # AI 학습용 특징값: 좋은 프레임 평균
        for k in FEATURE_KEYS:
            summary[k] = round(float(np.mean([f[k] for f in good])), 2)
        return summary, frames


# ------------------------------------------------------------------ 화면 표시
SEG_COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0)]


def draw_overlay(img, f, board):
    out = img.copy()
    if board.last_ids is not None:
        cv2.aruco.drawDetectedMarkers(out, board.last_corners, board.last_ids)
    if "px" in f:
        p = f["px"]
        ip = lambda q: (int(q[0]), int(q[1]))
        knee = mid(*p["knees"]); ank = mid(*p["ankles"])
        chain = [p["top"], p["neck"], p["pelvis"], knee, ank]
        for a, b, col in zip(chain, chain[1:], SEG_COLORS):     # ①~④ 마디 색 구분
            cv2.line(out, ip(a), ip(b), col, 4)
        for q in chain:
            cv2.circle(out, ip(q), 6, (255, 255, 255), -1)
        cv2.line(out, ip(ank), (ip(ank)[0], out.shape[0] - 1), SEG_COLORS[4], 4)   # ⑤ 발목 → 바닥
        y = 40
        for txt in (f'{f["height_cm"]:.1f} cm (+-{max(f["sigma_cm"], 0):.1f})  {f["status"]}',
                    f'head {f["seg_head_cm"]:.1f} torso {f["seg_torso_cm"]:.1f} '
                    f'thigh {f["seg_thigh_cm"]:.1f} shin {f["seg_shin_cm"]:.1f} ankle {f["seg_ankle_cm"]:.1f}',
                    f'sum {f["raw_sum_cm"]:.1f}  direct {f["direct_top_cm"]:.1f}',
                    " ".join(f["reasons"])):
            cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y += 32
    else:
        cv2.putText(out, f["status"], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return out


def open_camera(cfg):
    if os.name == "nt":
        cap = cv2.VideoCapture(cfg["camera_index"], cv2.CAP_DSHOW)
    elif sys.platform.startswith("linux"):              # 라즈베리파이: V4L2 + MJPG
        cap = cv2.VideoCapture(cfg["camera_index"], cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    else:
        cap = cv2.VideoCapture(cfg["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        raise SystemExit("카메라를 못 열었어 → config.json의 camera_index를 0, 1, 2로 바꿔봐")
    return cap


def make_markers(cfg, px=600):
    """인쇄용 마커 PNG. 인쇄 후 검은 사각형 한 변을 재서 marker_size_cm에 넣을 것"""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for k in cfg["markers"]:
        img = cv2.aruco.generateImageMarker(d, int(k), px)
        img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)  # 흰 여백 필수
        name = os.path.join(HERE, f"marker_{k}.png")
        cv2.imwrite(name, img)
        print("저장:", name)


# ------------------------------------------------------------------ 실시간 테스트
if __name__ == "__main__":
    cfg = load_config()
    if "--markers" in sys.argv:
        make_markers(cfg)
        sys.exit()
    m = HeightMeasurer(cfg)
    cap = open_camera(cfg)
    print("[스페이스] 15프레임 측정   [q] 종료")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("프레임 읽기 실패"); break
        img = m.prepare(frame)
        f = m.measure_frame(img)
        view = draw_overlay(img, f, m.board)
        scale = 900 / view.shape[0]
        cv2.imshow("measure (q: quit, space: burst)", cv2.resize(view, None, fx=scale, fy=scale))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            imgs = []
            for _ in range(cfg["burst_frames"]):
                ok, fr = cap.read()
                if ok:
                    imgs.append(m.prepare(fr))
            summary, _ = m.measure_burst(imgs)
            print("RESULT:", json.dumps(summary, ensure_ascii=False))
    cap.release()
    cv2.destroyAllWindows()
