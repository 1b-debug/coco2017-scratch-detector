"""用定稿评分记录制作中文演示。"""

import json
import os
from pathlib import Path
from functools import lru_cache
import subprocess
from PIL import Image, ImageDraw, ImageFont

base = Path("results")
data = json.loads((base / "paired/receipts.json").read_bytes())
scores = data["evaluation"]["receipts"]
diff = [
    100
    * (
        scores[f"small-12000-s{s}"]["scores"]["AP_small"]
        - scores[f"tiny-12000-s{s}"]["scores"]["AP_small"]
    )
    for s in (17, 29, 43)
]
assert [round(x, 3) for x in diff] == [-0.395, 0.210, -0.050]
case = data["cases"]["17"]
assert [case[k]["count"] for k in ("recovered", "lost")] == [233, 55]
blue, orange, white, gray = "#56dfce", "#ffb476", "#f2f7ff", "#b3c9de"
pages = [
    (
        "更细的特征图能改善小目标检测吗？",
        "COCO 2017  ·  六类道路目标  /  384 像素输入",
        [("训练图像", "12,000 张"), ("每次更新", "16 张"), ("复评图像", "4,500 张")],
        "每组从随机权重开始，训练 3,000 步，恰好遍历训练池四次。",
    ),
    (
        "增加步长 4 分支后，小目标 AP 有升有降",
        "配对差值  ·  新模型减原版  /  单位为 AP 点",
        [(f"种子  {s}", f"{v:+.3f}") for s, v in zip([17, 29, 43], diff)],
        "要求三个种子均提高，平均至少提高 0.5 点。实测平均下降 0.078 点。",
    ),
    (
        "同一阈值下，恢复和漏检同时出现",
        "开发集  ·  种子 17  /  分数 ≥ 0.10  /  IoU ≥ 0.50",
        [
            ("新增命中", "233 个小目标"),
            ("新增漏检", "55 个小目标"),
            ("首例", "图 3255 行人恢复，图 17627 汽车漏检"),
        ],
        "单一阈值下的命中数没有计入误报，也无法反映完整的置信度排序。",
    ),
    (
        "总 AP 略有上升，推理耗时增加",
        "三种子均值  ·  原版 → 增设步长 4 分支  /  CPU 单图",
        [
            ("六类 AP", "2.830    →    2.954"),
            ("小目标 AP", "0.889    →    0.810"),
            ("时延中位数", "24.409    →    54.703 毫秒"),
        ],
        "并发负载会影响时延。三次训练和既有验证集只能说明本轮短训表现。",
    ),
]


@lru_cache(None)
def font(n):
    return ImageFont.truetype(os.getenv("CJK_FONT", "msyh.ttc"), n)


def frame(n):
    im = Image.new("RGB", (1280, 720), "#0c1b2c")
    d = ImageDraw.Draw(im)

    def txt(x, y, s, size=28, c=white):
        f = font(size)
        a, b, e, h = d.textbbox((x, y), s, font=f, anchor="lm")
        assert 0 <= a < e <= 1279 and 0 <= b < h <= 719
        d.text((x, y), s, font=f, anchor="lm", fill=c)

    i, t = divmod(n, 100)
    title, sub, rows, cap = pages[i]
    txt(
        64,
        55,
        "TinyDet    /    目标检测                                      COCO 2017    ·    配对实验 v1",
        24,
        blue,
    )
    txt(1100, 55, f"0{i + 1} / 04", 24, gray)
    txt(64, 133, title, 43)
    txt(64, 203, sub, 26, gray)
    for j, (a, b) in enumerate(rows):
        y = 306 + j * 101
        d.rounded_rectangle((61, y - 40, 1219, y + 40), 12, "#152d45")
        txt(92, y, a, 30, gray)
        if i == 1:
            d.line((752, y - 31, 752, y + 31), gray, 2)
            v = diff[j]
            end = 752 + int(920 * v * min(1, (t + 1) / 30))
            d.rectangle(
                (min(end, 752), y - 15, max(end, 752), y + 15),
                blue if v > 0 else orange,
            )
        txt(
            1030 if i == 1 else 380,
            y,
            b,
            35,
            orange if i == 1 and diff[j] < 0 else blue,
        )
    txt(
        64,
        585,
        "数据来源    results/paired/receipts.json    ·    历史定稿记录",
        21,
        gray,
    )
    d.rectangle((0, 616, 1279, 719), "#1a354e")
    txt(64, 665, cap, 28)
    d.rectangle((0, 713, 1279 * (n + 1) / 400, 719), blue)
    return im


if __name__ == "__main__":
    cmd = [
        os.getenv("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "10",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(base / "demo.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(400):
            proc.stdin.write(frame(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("视频编码失败")
