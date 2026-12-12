"""
make_assets.py — TFT에 띄울 한글 문구를 1비트 비트맵(assets.h)으로 만든다.
Uno는 한글 폰트를 못 넣어서 미리 그림으로 바꿔 PROGMEM에 넣는 방식.
문구를 바꾸면 이 파일 수정 → python make_assets.py → 스케치 다시 업로드.
필요: pip install pillow
"""
import os
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
# 노트북(윈도우)에서 돌릴 땐 맑은 고딕 굵게, 리눅스에선 Noto Sans CJK KR
FONT_CANDIDATES = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 1),
    ("C:/Windows/Fonts/malgunbd.ttf", 0),
]

# 기구 번호 순서 그대로 (station.py / rides.json과 같아야 함)
RIDES = ["무당벌레", "개구리점프", "꼬마기차", "스윙거", "회전컵", "미니바이킹",
         "회전목마", "스윙베어", "디노기차", "슈퍼바이킹", "후룸라이드", "범퍼카",
         "매직스윙", "회전그네", "드롭타워", "슈퍼점프", "패밀리코스터"]

# (C 이름, 문구, 글자 크기px)
TEXTS = [
    ("T_IDLE1", "키를 재 볼까요?", 30),
    ("T_IDLE2", "발판 위에 서 주세요", 20),
    ("T_MEAS1", "재는 중이에요", 30),
    ("T_MEAS2", "움직이지 말고 가만히", 20),
    ("T_HOLD1", "다시 재 볼게요", 30),
    ("T_HOLD2", "똑바로 서서 앞을 봐 주세요", 20),
    ("T_SEC_G", "탈 수 있어요", 20),
    ("T_SEC_O", "보호자와 함께 타요", 20),
    ("T_SEC_Y", "직원에게 물어보세요", 20),
    ("T_SEC_R", "아쉽지만 못 타요", 20),
]
RIDE_PX = 20


def load_font(px):
    for path, idx in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, px, index=idx)
    raise SystemExit("한글 폰트를 못 찾았어 → FONT_CANDIDATES에 경로 추가")


def render(text, px):
    """글자를 그리고 잉크 있는 부분만 잘라 (w, h, bytes) 반환. h는 px로 고정해 줄 맞춤."""
    font = load_font(px)
    pad = px
    img = Image.new("L", (px * len(text) + pad * 2, px * 2), 0)
    ImageDraw.Draw(img).text((pad, pad // 2), text, font=font, fill=255)
    bw = img.point(lambda v: 255 if v > 128 else 0)
    box = bw.getbbox()
    x0, x1 = box[0], box[2]
    # 세로는 글자 높이 기준으로 고정 (위아래 정렬 맞추려고)
    asc = pad // 2
    y0, y1 = asc, asc + int(px * 1.15)
    crop = bw.crop((x0, y0, x1, y1))
    w, h = crop.size
    data = []
    for y in range(h):
        for bx in range(0, w, 8):
            b = 0
            for k in range(8):
                x = bx + k
                if x < w and crop.getpixel((x, y)) > 0:
                    b |= 0x80 >> k
            data.append(b)
    return w, h, data


def c_array(name, w, h, data):
    lines = [f"// {w}x{h}", f"const uint8_t {name}[] PROGMEM = {{"]
    for i in range(0, len(data), 16):
        lines.append("  " + ", ".join(f"0x{b:02X}" for b in data[i:i + 16]) + ",")
    lines.append("};")
    return "\n".join(lines)


def main():
    out = ["// make_assets.py가 자동 생성 — 직접 고치지 말 것", "#pragma once",
           "#include <Arduino.h>", "struct Bmp { const uint8_t* data; uint16_t w; uint8_t h; };", ""]
    total = 0
    for name, text, px in TEXTS:
        w, h, d = render(text, px)
        total += len(d)
        out.append(c_array(name + "_D", w, h, d))
        out.append(f"const Bmp {name} = {{{name}_D, {w}, {h}}};\n")
    ride_names = []
    for i, text in enumerate(RIDES):
        w, h, d = render(text, RIDE_PX)
        total += len(d)
        out.append(c_array(f"R{i}_D", w, h, d))
        ride_names.append(f"{{R{i}_D, {w}, {h}}}")
    out.append("const Bmp RIDE_BMP[17] = {\n  " + ",\n  ".join(ride_names) + "\n};")
    with open(os.path.join(HERE, "assets.h"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"assets.h 생성 완료 — 비트맵 {total} 바이트")


if __name__ == "__main__":
    main()
