"""
4_train.py — 키 보정 모델(A)·신뢰 모델(B) 학습, 검증, 최종 평가
규칙은 claude/preregistration-2026-12-02.md 를 그대로 따름

실행
    python 4_train.py            S1·S2로 학습 + 사람 단위 교차검증(LOPO)
                                 → 모델 저장, thresholds.json, results/train_*.txt
    python 4_train.py --final    저장된 모델로 S3(잠근 테스트) 최종 평가 → results/final_*.txt
                                 잠근 테스트라서 한 번만. 다시 돌리려면 --again (리포트에 사유 기록)

필요: pip install scikit-learn pandas scipy joblib

방법 3가지 (리포트 Section 5 표의 세 줄)
    baseline : 자세 규칙 통과 프레임의 단순 합 중앙값 (AI 없음)
    first    : 선형 보정 모델(Ridge + 선형 분위 회귀) + 자세 규칙
    final    : LOPO로 고른 보정 모델(+ 쓸모 있으면 신뢰 모델 B)
"""
import argparse, glob, json, os, shutil, sys, time

import numpy as np
import pandas as pd

import measure
import station

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RES_DIR = os.path.join(HERE, "results")

TRAIN_SESSIONS = ["S1", "S2"]
TEST_SESSION = "S3"
A_SETS = ["A_STRAIGHT", "B_10CM", "C_KNEE_BENT", "H_STRAIGHT_AGAIN"]   # 모델 A 학습용 세트
A_FEATURES = ["seg_head_cm", "seg_torso_cm", "seg_thigh_cm", "seg_shin_cm", "seg_ankle_cm",
              "raw_sum_cm", "direct_top_cm", "foreshort_thigh", "foreshort_shin",
              "knee_l", "knee_r", "torso_deg"]
BAD_ERR_CM = 1.5            # 모델 B 라벨: 오차가 이보다 크면 1
OFFSETS = [-3, -2, -1, -0.5, 0.5, 1, 2, 3]     # 가상 기준선 = 실제 키 + offset
GREEN_CANDS = [0.95, 0.975, 0.99, 0.995, 0.999]
RED_CANDS = [0.10, 0.05, 0.025, 0.01]
N_BOOT = 1000
SEED = 0

HEIGHT_PATH = os.path.join(HERE, "height_model.joblib")
LINEAR_PATH = os.path.join(HERE, "height_model_linear.joblib")
TRUST_PATH = os.path.join(HERE, "trust_model.joblib")


# ================================================================== 데이터
def load_frames(sessions):
    dfs = []
    for s in sessions:
        p = os.path.join(DATA_DIR, f"{s}_frames.csv")
        if not os.path.exists(p):
            print(f"  {os.path.basename(p)} 없음 → {s} 빼고 진행")   # S2 수집 전에 S1만으로 첫 학습 가능
            continue
        dfs.append(pd.read_csv(p, encoding="utf-8-sig"))
    if not dfs:
        raise SystemExit(f"데이터 파일이 하나도 없음 ({', '.join(sessions)})")
    df = pd.concat(dfs, ignore_index=True)
    df["hand_up"] = df["hand_up"].astype(bool)
    recs = df.to_dict("records")
    df["hard_ok"] = np.array([not measure.hard_reasons(r) for r in recs])
    df["rule_ok"] = df["hard_ok"].values & np.array([not measure.rule_reasons(r) for r in recs])
    return df


def data_summary(df, out):
    out.append("\n[데이터 개수] 세션 × 사람 = 세트 수 (프레임 수)")
    g = df.groupby(["session", "person"]).agg(sets=("burst_id", "nunique"), frames=("burst_id", "size"))
    out.append(g.to_string())
    out.append("\n[세트 종류별 개수]")
    out.append(df.groupby("set_label")["burst_id"].nunique().to_string())
    p = df.drop_duplicates(["session", "person"])
    d = (p["true_h1_cm"] - p["true_h2_cm"]).abs()
    out.append(f"\n[정답 키 측정자 2명 일치도] 사람-세션 {len(p)}건, |차이| 평균 {d.mean():.2f}cm, 최대 {d.max():.2f}cm")


# ================================================================== 모델 A (보정량)
def fit_A(df, kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge, QuantileRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    X = df[A_FEATURES].values
    y = (df["true_cm"] - df["raw_sum_cm"]).values
    if kind == "linear":
        mid = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        q = lambda a: make_pipeline(StandardScaler(), QuantileRegressor(quantile=a, alpha=0.01, solver="highs"))
    else:
        mid = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=150, max_depth=2,
                                        learning_rate=0.05, min_samples_leaf=20, random_state=SEED)
        q = lambda a: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=150, max_depth=2,
                                                learning_rate=0.05, min_samples_leaf=20, random_state=SEED)
    return {"mid": mid.fit(X, y), "lo": q(0.05).fit(X, y), "hi": q(0.95).fit(X, y),
            "features": A_FEATURES, "target": "residual", "kind": kind}


def predict_A(model, df):
    """프레임별 (키, σ). measure.HeightModel.predict_height와 같은 계산"""
    if model is None:
        return df["raw_sum_cm"].values.astype(float), np.full(len(df), -1.0)
    X = df[model["features"]].values
    base = df["raw_sum_cm"].values
    mid = base + model["mid"].predict(X)
    lo = base + model["lo"].predict(X)
    hi = base + model["hi"].predict(X)
    return mid, np.maximum((hi - lo) / (2 * 1.645), 0.3)


def lopo_A(df, kind):
    """사람 1명씩 빼고 학습 → 그 사람 전체 프레임 예측 (out-of-fold)"""
    h = np.zeros(len(df)); s = np.zeros(len(df))
    for p in df["person"].unique():
        te = (df["person"] == p).values
        tr = df[~te & df["set_label"].isin(A_SETS).values & df["hard_ok"].values]
        model = fit_A(tr, kind)
        h[te], s[te] = predict_A(model, df[te])
    return h, s


# ================================================================== 모델 B (신뢰)
def make_B(kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced",
                                  random_state=SEED)


def lopo_B(df, labels, kind):
    prob = np.zeros(len(df))
    X = df[measure.FEATURE_KEYS].values
    for p in df["person"].unique():
        te = (df["person"] == p).values
        if len(set(labels[~te])) < 2:
            prob[te] = 0.0
            continue
        clf = make_B(kind).fit(X[~te], labels[~te])
        prob[te] = clf.predict_proba(X[te])[:, 1]
    return prob


# ================================================================== 세트 단위 결과
def burst_results(df, h, s, keep_mask, use_model_sigma):
    """프레임별 예측 → 세트(15프레임)별 키·오차. live measure_burst + station과 같은 계산 (초음파 없음)"""
    d = df.assign(_h=h, _s=s, _k=keep_mask)
    rows = []
    for bid, g in d.groupby("burst_id", sort=False):
        k = g[g["_k"]]
        r = {"burst_id": bid, "session": g["session"].iat[0], "person": g["person"].iat[0],
             "set_label": g["set_label"].iat[0], "true_cm": g["true_cm"].iat[0], "n_keep": len(k)}
        if len(k) < measure.MIN_GOOD_FRAMES:
            r.update({"status": "HOLD", "h": np.nan, "err": np.nan})
        else:
            hh = float(np.median(k["_h"]))
            spread = float(np.std(k["_h"]))
            err = max(station.MIN_ERR_CM, 2 * spread)
            if use_model_sigma:
                err = max(err, station.ERR_Z * float(np.median(k["_s"])))
            r.update({"status": "RESULT", "h": hh, "err": round(err, 1)})
        rows.append(r)
    b = pd.DataFrame(rows)
    b["abs_err"] = (b["h"] - b["true_cm"]).abs()
    return b


def method_results(df, A, B_clf, use_rules_without_B=True):
    """한 방법의 세트별 결과. A=None이면 단순 합, B_clf 있으면 신뢰 모델로 거름"""
    h, s = predict_A(A, df)
    if B_clf is not None:
        bad = B_clf.predict_proba(df[measure.FEATURE_KEYS].values)[:, 1]
        keep = df["hard_ok"].values & (bad <= measure.TRUST_BAD_MAX)
    else:
        keep = df["rule_ok"].values
    return burst_results(df, h, s, keep, use_model_sigma=A is not None)


# ================================================================== 판정 지표
def decision_table(b, green, red):
    """가상 기준선 판정. HOLD는 노랑(직원 확인)으로 셈"""
    rows = []
    for _, r in b.iterrows():
        for off in OFFSETS:
            L = r["true_cm"] + off
            ok = r["true_cm"] >= L                       # 실제로 통과인가
            if r["status"] != "RESULT":
                c = "Y"
            else:
                c = station.judge_limit(r["h"], r["err"] / station.ERR_Z, L, None, green, red)
            rows.append({"burst_id": r["burst_id"], "person": r["person"], "offset": off, "truth": "PASS" if ok else "FAIL",
                         "call": c, "far": abs(off) >= 2})
    return pd.DataFrame(rows)


def decision_summary(dt, name, out):
    tab = pd.crosstab(dt["call"], dt["truth"]).reindex(index=["G", "Y", "R"], columns=["PASS", "FAIL"], fill_value=0)
    n_fail = int((dt["truth"] == "FAIL").sum())
    unsafe = int(((dt["call"] == "G") & (dt["truth"] == "FAIL")).sum())
    wrong_red = int(((dt["call"] == "R") & (dt["truth"] == "PASS")).sum())
    far = dt[dt["far"]]
    yellow_far = (far["call"] == "Y").mean() if len(far) else float("nan")
    out.append(f"\n[판정 — {name}] 가상 기준선 {len(dt)}건 (세트 × offset {OFFSETS})")
    out.append(tab.to_string())
    # offset끼리는 같은 측정값을 공유해서 독립이 아님 → 상한은 세트 수 기준(보수적)으로 계산
    n_b = dt.loc[dt["truth"] == "FAIL", "burst_id"].nunique()
    up = f" (rule of three 95% 상한 ≈ {3 / n_b:.1%}, 세트 {n_b}개 기준)" if unsafe == 0 and n_b else ""
    out.append(f"  위험한 초록 {unsafe}/{n_fail}{up} | 잘못된 빨강 {wrong_red}/{len(dt) - n_fail} | "
               f"노랑 비율(|차이|≥2cm) {yellow_far:.1%} | 노랑 비율(전체) {(dt['call'] == 'Y').mean():.1%}")
    return unsafe, wrong_red, yellow_far


def tune_thresholds(b, out):
    """검증(LOPO) 결과로 확률 기준 선택: 위험한 초록 0건인 가장 낮은 초록 기준, 잘못된 빨강 0건인 가장 높은 빨강 기준"""
    green = None
    for g in GREEN_CANDS:
        dt = decision_table(b, g, 0.0)
        if ((dt["call"] == "G") & (dt["truth"] == "FAIL")).sum() == 0:
            green = g
            break
    if green is None:
        green = GREEN_CANDS[-1]
        out.append(f"⚠ 어떤 초록 기준에서도 위험한 초록이 남음 → 가장 엄격한 {green} 사용 (리포트에 기록)")
    red = None
    for rd in RED_CANDS:
        dt = decision_table(b, 1.0, rd)
        if ((dt["call"] == "R") & (dt["truth"] == "PASS")).sum() == 0:
            red = rd
            break
    if red is None:
        red = RED_CANDS[-1]
        out.append(f"⚠ 어떤 빨강 기준에서도 잘못된 빨강이 남음 → 가장 엄격한 {red} 사용")
    return green, red


# ================================================================== MAE 비교
def mae_table(results, out, title):
    """results: {이름: 세트별 결과}. 모든 방법이 결과를 낸 세트(교집합)로 MAE 비교"""
    ok = None
    for b in results.values():
        ids = set(b.loc[b["status"] == "RESULT", "burst_id"])
        ok = ids if ok is None else ok & ids
    out.append(f"\n[{title}] 교집합 세트 {len(ok)}개 기준")
    rows = []
    for name, b in results.items():
        bi = b[b["burst_id"].isin(ok)]
        cover = ((bi["true_cm"] - bi["h"]).abs() <= bi["err"]).mean() if len(bi) else float("nan")
        rows.append({"method": name, "MAE_cm": round(bi["abs_err"].mean(), 3),
                     "median_AE_cm": round(bi["abs_err"].median(), 3),
                     "max_AE_cm": round(bi["abs_err"].max(), 3),
                     "HOLD_rate": round((b["status"] != "RESULT").mean(), 3),
                     "cover_90pct": round(cover, 3)})
    out.append(pd.DataFrame(rows).to_string(index=False))
    out.append("  (cover_90pct = 실제 키가 h ± err 안에 든 비율, 목표 85~95%)")
    # 자세별 MAE
    per = {name: b[b["burst_id"].isin(ok)].groupby("set_label")["abs_err"].mean().round(2)
           for name, b in results.items()}
    out.append("\n  자세별 MAE (cm)")
    out.append(pd.DataFrame(per).to_string())
    return ok


def compare_stats(b_base, b_model, ids, out, name):
    """사람 단위: Wilcoxon 부호순위 + 부트스트랩 95% CI (MAE 차이 = 모델 − 기준선)"""
    from scipy.stats import wilcoxon
    x = b_base[b_base["burst_id"].isin(ids)].set_index("burst_id")["abs_err"]
    y = b_model[b_model["burst_id"].isin(ids)].set_index("burst_id")["abs_err"]
    person = b_base.set_index("burst_id").loc[x.index, "person"]
    d = pd.DataFrame({"person": person, "base": x, "model": y.loc[x.index]})
    pp = d.groupby("person")[["base", "model"]].mean()
    diff = pp["model"] - pp["base"]
    out.append(f"\n[통계 — {name} vs baseline] 사람 {len(pp)}명")
    out.append(pp.round(3).assign(diff=diff.round(3)).to_string())
    if len(pp) >= 2 and (diff != 0).any():
        st = wilcoxon(pp["model"], pp["base"], alternative="two-sided")
        out.append(f"  Wilcoxon 부호순위 (사람별 평균 오차, 양측): p = {st.pvalue:.4f} → "
                   f"{'유의함' if st.pvalue < 0.05 else '유의하지 않음'} (α = 0.05)")
    rng = np.random.default_rng(SEED)
    persons = pp.index.values
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(persons, size=len(persons), replace=True)
        dd = pd.concat([d[d["person"] == p] for p in pick])
        boots.append(dd["model"].mean() - dd["base"].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out.append(f"  MAE 차이 {d['model'].mean() - d['base'].mean():+.3f}cm, "
               f"사람 단위 부트스트랩 {N_BOOT}회 95% CI [{lo:+.3f}, {hi:+.3f}]"
               f" → {'0 포함 안 함' if hi < 0 or lo > 0 else '0 포함'}")


def save_text(prefix, out):
    os.makedirs(RES_DIR, exist_ok=True)
    path = os.path.join(RES_DIR, f"{prefix}_{time.strftime('%m%d_%H%M%S')}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))
    print("\n저장:", path)
    return path


# ================================================================== 학습 (S1·S2)
def train():
    import joblib
    out = [f"4_train.py 학습 — {time.strftime('%Y-%m-%d %H:%M:%S')}  세션 {TRAIN_SESSIONS}"]
    df = load_frames(TRAIN_SESSIONS)
    if df["person"].nunique() < 3:
        raise SystemExit("사람이 3명 미만 → LOPO 불가")
    data_summary(df, out)

    # 1) 모델 A 후보 LOPO
    base = burst_results(df, *predict_A(None, df), df["rule_ok"].values, False)
    res = {"baseline": base}
    oof = {}
    for kind in ("linear", "gb"):
        h, s = lopo_A(df, kind)
        oof[kind] = (h, s)
        res[f"A_{kind}"] = burst_results(df, h, s, df["rule_ok"].values, True)
    ids = mae_table(res, out, "LOPO 검증 MAE — 모델 A 후보")
    mae = {k: res[k][res[k]["burst_id"].isin(ids)]["abs_err"].mean() for k in res}
    best = min(("linear", "gb"), key=lambda k: mae[f"A_{k}"])
    adopt_A = mae[f"A_{best}"] < mae["baseline"]
    out.append(f"\n→ 최선 후보 A_{best} MAE {mae[f'A_{best}']:.3f} vs baseline {mae['baseline']:.3f} → "
               f"{'채택' if adopt_A else '기각 (단순 합보다 안 좋음 → 단순 합 사용)'}")

    # 2) 모델 B: 라벨 = 실제 쓰는 키 추정(채택된 A 또는 단순 합)의 out-of-fold 오차
    h_use, s_use = oof[best] if adopt_A else predict_A(None, df)
    labels = (np.abs(h_use - df["true_cm"].values) > BAD_ERR_CM).astype(int)
    out.append(f"\n[모델 B 라벨] 오차 > {BAD_ERR_CM}cm 프레임 비율 {labels.mean():.1%} ({labels.sum()}/{len(labels)})")
    adopt_B, best_B = False, None
    if 0 < labels.sum() < len(labels):
        from sklearn.metrics import average_precision_score, roc_auc_score
        scores = {}
        for kind in ("logistic", "rf"):
            p = lopo_B(df, labels, kind)
            scores[kind] = (average_precision_score(labels, p), roc_auc_score(labels, p), p)
            out.append(f"  B_{kind}: LOPO AP {scores[kind][0]:.3f}, AUC {scores[kind][1]:.3f} (기준 AP = {labels.mean():.3f})")
        best_B = max(scores, key=lambda k: scores[k][0])
        p = scores[best_B][2]
        keep_B = df["hard_ok"].values & (p <= measure.TRUST_BAD_MAX)
        b_rule = burst_results(df, h_use, s_use, df["rule_ok"].values, adopt_A)
        b_B = burst_results(df, h_use, s_use, keep_B, adopt_A)
        ids2 = mae_table({"rules": b_rule, f"B_{best_B}": b_B}, out, "LOPO 검증 — 자세 규칙 vs 신뢰 모델 B")
        m_rule = b_rule[b_rule["burst_id"].isin(ids2)]["abs_err"].mean()
        m_B = b_B[b_B["burst_id"].isin(ids2)]["abs_err"].mean()
        hold_rule = (b_rule["status"] != "RESULT").mean()
        hold_B = (b_B["status"] != "RESULT").mean()
        adopt_B = m_B <= m_rule and hold_B <= hold_rule + 0.10
        out.append(f"→ B_{best_B}: MAE {m_B:.3f} vs 규칙 {m_rule:.3f}, HOLD {hold_B:.1%} vs {hold_rule:.1%} → "
                   f"{'채택' if adopt_B else '기각 (자세 규칙 유지)'}")
        final_b = b_B if adopt_B else b_rule
    else:
        out.append("  라벨이 한쪽뿐 → 모델 B 학습 안 함")
        final_b = burst_results(df, h_use, s_use, df["rule_ok"].values, adopt_A)

    # 3) 확률 기준 조정 (최종 파이프라인의 LOPO 결과로)
    green, red = tune_thresholds(final_b, out)
    out.append(f"\n[확률 기준] 초록 ≥ {green} / 빨강 ≤ {red}  (검증 데이터 S1·S2 LOPO로 선택)")
    decision_summary(decision_table(final_b, green, red), "최종 파이프라인 LOPO", out)

    # 4) 전체 학습 데이터로 다시 학습해서 저장
    trA = df[df["set_label"].isin(A_SETS) & df["hard_ok"]]
    joblib.dump(fit_A(trA, "linear"), LINEAR_PATH)          # 최종 평가 표의 first model
    for p in (HEIGHT_PATH, TRUST_PATH):
        if os.path.exists(p):
            shutil.move(p, p.replace(".joblib", f"_old_{time.strftime('%m%d_%H%M%S')}.joblib"))
    if adopt_A:
        joblib.dump(fit_A(trA, best), HEIGHT_PATH)
    if adopt_B:
        clf = make_B(best_B).fit(df[measure.FEATURE_KEYS].values, labels)
        joblib.dump({"clf": clf, "features": measure.FEATURE_KEYS, "kind": best_B}, TRUST_PATH)
    with open(station.THRESH_PATH, "w", encoding="utf-8") as f:
        json.dump({"green_p": green, "red_p": red, "chosen_on": "S1+S2 LOPO",
                   "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "height_model": best if adopt_A else "none", "trust_model": best_B if adopt_B else "none"},
                  f, indent=2, ensure_ascii=False)
    out.append(f"\n저장: {os.path.basename(LINEAR_PATH)}"
               + (f", {os.path.basename(HEIGHT_PATH)}({best})" if adopt_A else "")
               + (f", {os.path.basename(TRUST_PATH)}({best_B})" if adopt_B else "")
               + ", thresholds.json")
    save_text("train", out)


# ================================================================== 최종 평가 (S3, 한 번만)
def final(again):
    import joblib
    done = glob.glob(os.path.join(RES_DIR, "final_*.txt"))
    if done and not again:
        raise SystemExit(f"이미 최종 평가함 ({os.path.basename(done[0])}). 잠근 테스트는 한 번만 → 꼭 필요하면 --again")
    if not os.path.exists(LINEAR_PATH) or not os.path.exists(station.THRESH_PATH):
        raise SystemExit("먼저 python 4_train.py 로 학습")
    with open(station.THRESH_PATH, encoding="utf-8") as f:
        th = json.load(f)
    green, red = th["green_p"], th["red_p"]
    lin = joblib.load(LINEAR_PATH)
    A = joblib.load(HEIGHT_PATH) if os.path.exists(HEIGHT_PATH) else None
    B = joblib.load(TRUST_PATH)["clf"] if os.path.exists(TRUST_PATH) else None

    out = [f"4_train.py 최종 평가 — {time.strftime('%Y-%m-%d %H:%M:%S')}  테스트 {TEST_SESSION} (잠근 테스트)",
           f"모델: A={'none' if A is None else A['kind']}, B={'none' if B is None else 'yes'}, "
           f"기준 초록 ≥ {green} / 빨강 ≤ {red}"]
    if again:
        out.append("⚠ --again: 두 번째 이상 평가 → 리포트에 사유 기록")
    df = load_frames([TEST_SESSION])
    data_summary(df, out)

    res = {"baseline": method_results(df, None, None),
           "first(linear)": method_results(df, lin, None),
           "final": method_results(df, A, B)}
    ids = mae_table(res, out, "최종 MAE — 전체 테스트")
    for name in ("first(linear)", "final"):
        compare_stats(res["baseline"], res[name], ids, out, name)

    ext = {k: v[v["person"].str.startswith("E")] for k, v in res.items()}
    if len(ext["baseline"]):
        mae_table(ext, out, "외부 참가자만 (처음 보는 사람, 검정 없음)")

    for name, b in res.items():
        decision_summary(decision_table(b, green, red), name, out)

    os.makedirs(RES_DIR, exist_ok=True)
    allb = pd.concat([b.assign(method=k) for k, b in res.items()])
    allb.to_csv(os.path.join(RES_DIR, f"final_bursts_{time.strftime('%m%d_%H%M%S')}.csv"),
                index=False, encoding="utf-8-sig")
    save_text("final", out)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()
    final(a.again) if a.final else train()
