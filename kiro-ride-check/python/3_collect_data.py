"""
3_collect_data.py — 학습·검증 데이터 수집 (S1, S2)
S3(잠근 테스트)는 이걸 쓰지 말고 station.py --session S3 로 측정 (C5 연출 시험 겸함)

실행
    python 3_collect_data.py --session S1

순서
    1) 콘솔에 사람 ID, 정답 키(측정자 2명 각각 2회 평균) 입력
    2) 창 아래쪽에 나오는 세트 라벨대로 자세 잡고 [스페이스] → 15프레임 측정·기록
    3) 11세트 끝나면 [n] → 다음 사람

창에서 키
    [스페이스] 측정   [x]/Backspace 방금 세트 취소   [n]/Enter 다음 사람   [q]/Esc 저장하고 종료
    (한글 입력 상태면 n·q·x가 안 먹음 → Enter·Esc·Backspace 쓰거나 한/영 키)
"""
import argparse, sys

import cv2

import measure
import dataset
import view


def ask_in_console(last_view, rec):
    """n 누른 뒤: 카메라 창에 '검은 창에서 입력' 안내를 띄우고 콘솔 입력을 받음"""
    if last_view is not None:
        v = last_view.copy()
        h, w = v.shape[:2]
        cv2.rectangle(v, (0, h // 2 - 110), (w, h // 2 + 110), (0, 220, 255), -1)
        cv2.putText(v, "TYPE IN THE BLACK CONSOLE WINDOW", (30, h // 2 - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4)
        cv2.putText(v, "person ID -> true height 1 -> true height 2", (30, h // 2 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
        scale = 900 / v.shape[0]
        cv2.imshow("collect", cv2.resize(v, None, fx=scale, fy=scale))
        cv2.waitKey(1)
    print("\n>>> 여기(검은 창)에 입력해. 다 치면 카메라 창으로 돌아가.")
    print(">>> 끝내려면: 사람 ID에서 그냥 엔터  (또는 Ctrl+C — 지금까지 측정한 건 저장됨)")
    return rec.new_person()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="S1 / S2")
    ap.add_argument("--force", action="store_true", help="S3를 여기서 받을 때만")
    a = ap.parse_args()
    session = a.session.upper()
    if session == "S3" and not a.force:
        raise SystemExit("S3는 station.py --session S3 로 측정해 (여기서 받으려면 --force)")

    cfg = measure.load_config()
    print("자세 인식 모델 불러오는 중...")
    m = measure.HeightMeasurer(cfg)
    if m.ai.h is not None or m.ai.t is not None:
        print("⚠ 학습된 모델 파일이 있음 → 학습 데이터 수집 때는 height_model/trust_model.joblib 을 다른 폴더로 옮겨둬")
    cap = measure.open_camera(cfg)
    rec = dataset.Recorder(session)
    if not ask_in_console(None, rec):
        return
    v = None

    print("[스페이스] 측정  [Backspace] 취소  [Enter] 다음 사람  [Esc] 종료  (한/영 상관없음)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("프레임 읽기 실패 → camera_index 확인")
                break
            img = m.prepare(frame)
            f = m.measure_frame(img)
            v = view.draw_camera(img, f, m.board)      # 마디 색 선 + 길이
            dataset.draw_banner(v, rec)
            scale = 900 / v.shape[0]
            cv2.imshow("collect", cv2.resize(v, None, fx=scale, fy=scale))
            key = cv2.waitKey(1) & 0xFF

            # 한글 입력 상태면 n·q·x가 ㅜ·ㅂ·ㅌ으로 들어가서 안 먹음 → 한/영 상관없는 키도 같이 받음
            if key in (ord("q"), 27):                       # q 또는 Esc
                break
            elif key in (ord("x"), 8):                      # x 또는 Backspace
                rec.undo()
            elif key in (ord("n"), 13):                     # n 또는 Enter
                if not ask_in_console(v, rec):
                    break
            elif key == ord(" "):
                if rec.done():                              # 11세트 끝났는데 또 스페이스 → 바로 다음 사람
                    if not ask_in_console(v, rec):
                        break
                    continue
                imgs = []
                for _ in range(cfg["burst_frames"]):
                    ok, fr = cap.read()
                    if ok:
                        imgs.append(m.prepare(fr))
                summary, frames = m.measure_burst(imgs)
                rec.add(summary, frames)
                if rec.done():                              # 11세트 끝 → 키 안 눌러도 자동으로 다음 사람 입력
                    print("\a")
                    if not ask_in_console(v, rec):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        rec.flush()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        main()
    except KeyboardInterrupt:
        print("\n종료 (Ctrl+C) — 측정한 세트는 data 폴더에 저장됨")
