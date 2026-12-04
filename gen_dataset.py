"""用滑鼠网页的着色器生成 YOLO 检测集。

图形模板换成 photo1_white 的白图：着色器同时画出正在跟踪的白块和周围的干扰坑。
白块按游戏过程从纯白淡成和干扰坑一样的浮雕。每一份都标成这一类。
倒计时和「开始」只画在画面上。

    python gen_dataset.py
    python gen_dataset.py --max-classes 1 --train-per-class 2 --val-per-class 1
"""

from __future__ import annotations

import argparse
import base64
import csv
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parent


def parse_scalar(text: str):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        parts = [part.strip() for part in text[1:-1].split(",")]
        return [parse_scalar(part) for part in parts if part]
    try:
        if any(ch in text for ch in ".eE"):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_config(path: Path) -> dict:
    config = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        config[key.strip()] = parse_scalar(value)
    return config


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate


def desktop_glsl(source: str) -> str:
    source = source.replace("#version 300 es", "#version 330 core")
    kept = [line for line in source.splitlines() if not line.startswith("precision ")]
    return "\n".join(kept) + "\n"


def grab_template(script: str, name: str) -> str:
    key = f'"{name}",`'
    start = script.find(key)
    if start < 0:
        raise RuntimeError(f"网页里没有 {name}")
    start += len(key)
    end = script.find("`", start)
    if end < 0:
        raise RuntimeError(f"{name} 没有结束")
    return script[start:end]


def grab_png(script: str, name: str) -> bytes:
    marker = f'"{name}","data:image/png;base64,'
    start = script.find(marker)
    if start < 0:
        raise RuntimeError(f"网页里没有图片 {name}")
    start += len(marker)
    end = script.find('"', start)
    return base64.b64decode(script[start:end])


@dataclass
class CountdownFrame:
    image: np.ndarray  # BGRA
    x: int
    y: int


@dataclass
class PageAssets:
    fragment: str
    vertex: str
    stone: np.ndarray
    countdown: list[CountdownFrame]


def load_page(path: Path) -> PageAssets:
    text = path.read_text(encoding="utf-8", errors="replace")
    starts = []
    cursor = 0
    while True:
        found = text.find("<script", cursor)
        if found < 0:
            break
        tag_end = text.find(">", found)
        close = text.find("</script>", tag_end)
        starts.append((tag_end + 1, close))
        cursor = close + 9
    if len(starts) < 3:
        raise RuntimeError("网页结构不符合预期")
    script = text[starts[2][0] : starts[2][1]]

    stone_buf = np.frombuffer(grab_png(script, "stone"), dtype=np.uint8)
    stone = cv2.imdecode(stone_buf, cv2.IMREAD_UNCHANGED)
    if stone is None:
        raise RuntimeError("土堆贴图解不出来")

    atlas_buf = np.frombuffer(grab_png(script, "native-atlas"), dtype=np.uint8)
    atlas = cv2.imdecode(atlas_buf, cv2.IMREAD_UNCHANGED)
    if atlas is None or atlas.ndim != 3 or atlas.shape[2] != 4:
        raise RuntimeError("倒计时图集解不出来")

    pattern = re.compile(
        r'name:"game/countdownEff/(\d+)",group:"countdownEff",index:(\d+),'
        r"atlas_rect:\{x:(\d+),y:(\d+),width:(\d+),height:(\d+)\},origin:\[(-?\d+),(-?\d+)\]"
    )
    frames = []
    for match in pattern.finditer(script):
        index = int(match.group(2))
        x, y, w, h = (int(match.group(i)) for i in range(3, 7))
        origin_x, origin_y = int(match.group(7)), int(match.group(8))
        crop = atlas[y : y + h, x : x + w].copy()
        # 与网页里 setPosition(-origin[0] - 9, -origin[1] - 32) 一致
        frames.append((index, CountdownFrame(crop, -origin_x - 9, -origin_y - 32)))
    frames.sort(key=lambda item: item[0])
    if len(frames) < 2:
        raise RuntimeError("没有倒计时画面")

    return PageAssets(
        fragment=grab_template(script, "arena-fragment"),
        vertex=grab_template(script, "arena-vertex"),
        stone=stone,
        countdown=[frame for _, frame in frames],
    )


def load_classes(index_path: Path, white_dir: Path, max_classes: int) -> list[dict]:
    classes = []
    with index_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            class_id = int(row["id"]) - 1
            file_name = row["file"]
            image_path = white_dir / file_name
            if not image_path.is_file():
                print(f"跳过缺失的白图 {file_name}（类别 {class_id}）", flush=True)
                classes.append({"id": class_id, "name": file_name, "mask": None})
                continue
            encoded = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise RuntimeError(f"读不到白图 {image_path}")
            if image.ndim == 2:
                mask = image
            elif image.shape[2] == 4:
                mask = image[:, :, 3]
            else:
                mask = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mask = np.where(mask > 16, mask, 0).astype(np.uint8)
            if int(mask.sum()) == 0:
                raise RuntimeError(f"白图是空的 {image_path}")
            classes.append({"id": class_id, "name": file_name, "mask": mask})
    classes.sort(key=lambda item: item["id"])
    if max_classes > 0:
        classes = classes[:max_classes]
    return classes


SHAPE_SAMPLE = r"""
shapeP = uintBitsToFloat(r3.yw);
{
    float cs = cos(uAngle);
    float sn = sin(uAngle);
    vec2 q = vec2(cs * shapeP.x - sn * shapeP.y, sn * shapeP.x + cs * shapeP.y);
    vec2 uv = q / uTexWorld + 0.5;
    activeSd = (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) ? 0.25 : texture(tShape, uv).r;
    float ang = uintBitsToFloat(floatBitsToUint(cb0[15]).y) * 2.0;
    float ca = cos(ang);
    float sa = sin(ang);
    vec2 screen = (v_texcoord - 0.5) * vec2(uintBitsToFloat(floatBitsToUint(cb0[141]).x) / uintBitsToFloat(floatBitsToUint(cb0[141]).y), 1.0);
    vec2 fieldP = vec2(ca * screen.x - sa * screen.y, sa * screen.x + ca * screen.y);
    float cell = uCell;
    vec2 base = floor(fieldP / cell);
    fieldSd = 0.25;
    bestId = vec2(0.0);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 id = base + vec2(float(i), float(j));
            float n1 = fract(sin(dot(id, vec2(127.1, 311.7))) * 43758.5453);
            float n2 = fract(sin(dot(id, vec2(269.5, 183.3))) * 43758.5453);
            vec2 center = (id + 0.5) * cell + (vec2(n1, n2) - 0.5) * cell * 0.45;
            float rot = (n1 - 0.5) * 6.2831853;
            float cr = cos(rot);
            float sr = sin(rot);
            vec2 delta = fieldP - center;
            vec2 local = vec2(cr * delta.x - sr * delta.y, sr * delta.x + cr * delta.y);
            vec2 fuv = local / uTexWorld + 0.5;
            float sd = (fuv.x < 0.0 || fuv.y < 0.0 || fuv.x > 1.0 || fuv.y > 1.0) ? 0.25 : texture(tShape, fuv).r;
            if (sd < fieldSd) {
                fieldSd = sd;
                bestId = id;
            }
        }
    }
}
"""


WATER_WARP = r"""
vec2 rippleHash(vec2 g) {
    float a = fract(sin(dot(g, vec2(127.1, 311.7))) * 43758.5453) * 2.0 - 1.0;
    float b = fract(sin(dot(g, vec2(268.75, 183.3))) * 43758.5453) * 2.0 - 1.0;
    return vec2(a, b);
}
float rippleCell(vec2 p) {
    float skew = (p.x + p.y) * 0.36602542;
    vec2 cell = floor(p + skew);
    float unskew = (cell.x + cell.y) * 0.21132487;
    vec2 p0 = p - (cell - unskew);
    float lower = p0.x > p0.y ? 1.0 : 0.0;
    vec2 p1 = p0 - vec2(lower, 1.0 - lower) + 0.21132487;
    vec2 p2 = p0 - 0.57735026;
    float w0 = pow(max(0.5 - dot(p0, p0), 0.0), 4.0);
    float w1 = pow(max(0.5 - dot(p1, p1), 0.0), 4.0);
    float w2 = pow(max(0.5 - dot(p2, p2), 0.0), 4.0);
    vec2 g0 = rippleHash(cell);
    vec2 g1 = rippleHash(cell + vec2(lower, 1.0 - lower));
    vec2 g2 = rippleHash(cell + 1.0);
    return (w0 * dot(g0, p0) + w1 * dot(g1, p1) + w2 * dot(g2, p2)) * 70.0;
}
vec2 waterWarp(vec2 p) {
    vec2 wave = vec2(0.0);
    float amplitude = 1.0;
    for (int i = 0; i < 4; i++) {
        float n = rippleCell(p);
        wave += vec2(n, n * 0.65) * amplitude;
        vec2 turned = vec2(0.8 * p.x + 0.6 * p.y, -0.6 * p.x + 0.8 * p.y);
        p = turned + n * 0.45;
        amplitude *= 0.5;
    }
    return wave;
}
"""


def patch_fragment(source: str) -> str:
    source = source.replace("void main() {", WATER_WARP + "void main() {", 1)
    source = source.replace(
        "uniform sampler2D t0;\nuniform int uHitTest;\nin vec2 v_texcoord;\nout vec4 fragColor;",
        "uniform sampler2D t0;\nuniform sampler2D tShape;\nuniform vec2 uTexWorld;\nuniform float uCell;\nuniform float uAngle;\n"
        "uniform int uHitTest;\nin vec2 v_texcoord;\nlayout(location = 0) out vec4 fragColor;\nlayout(location = 1) out vec4 fragId;\n"
        "vec2 shapeP;\nfloat activeSd;\nfloat fieldSd;\nvec2 bestId;",
    )
    needle = "r3.w = (floatBitsToUint((uintBitsToFloat(uvec4(r2.z)) * uintBitsToFloat(uvec4(r2.x)) + uintBitsToFloat(uvec4(r1.w))))).w;"
    if needle not in source:
        raise RuntimeError("着色器锚点找不到，网页版本对不上")
    source = source.replace(needle, needle + "\n" + SHAPE_SAMPLE, 1)
    source = source.replace(
        "r1.x = (floatBitsToUint(min(uintBitsToFloat(uvec4(r1.w)), uintBitsToFloat(uvec4(r1.x))))).x;",
        "r1.x = floatBitsToUint(vec4(min(activeSd, fieldSd))).x;",
        1,
    )
    source = source.replace(
        "r0.x = (selectBits(uvec4(0u), uvec4(0xffffffffu), lessThan(uintBitsToFloat(uvec4(0x00000000u)), uintBitsToFloat(uvec4(r0.x))))).x;\n\n"
        "r0.yzw = (floatBitsToUint((uintBitsToFloat(floatBitsToUint((-uintBitsToFloat(r1.xxyz)))) + uintBitsToFloat(floatBitsToUint(cb0[131]).xxyz)))).yzw;",
        "r0.x = floatBitsToUint(vec4(activeSd)).x;\n"
        "r0.x = (selectBits(uvec4(0u), uvec4(0xffffffffu), lessThan(uintBitsToFloat(uvec4(0x00000000u)), uintBitsToFloat(uvec4(r0.x))))).x;\n\n"
        "r0.yzw = (floatBitsToUint((uintBitsToFloat(floatBitsToUint((-uintBitsToFloat(r1.xxyz)))) + uintBitsToFloat(floatBitsToUint(cb0[131]).xxyz)))).yzw;",
        1,
    )
    source = source.replace(
        "r0.xy = (floatBitsToUint((uintBitsToFloat(r0.xyxx) * uintBitsToFloat(floatBitsToUint(cb0[130]).zwzz)))).xy;",
        "{\n"
        "    vec2 screen = (v_texcoord - vec2(0.5)) * vec2(uintBitsToFloat(floatBitsToUint(cb0[141]).x) / uintBitsToFloat(floatBitsToUint(cb0[141]).y), 1.0);\n"
        "    float clk = uintBitsToFloat(floatBitsToUint(cb0[15]).y);\n"
        "    vec2 rip = waterWarp(screen * 5.5 + vec2(clk, -clk * 0.6));\n"
        "    vec2 uv = uintBitsToFloat(r0.xy);\n"
        "    uv += rip * 0.04;\n"
        "    r0.xy = floatBitsToUint(uv.xyxy).xy;\n"
        "}\n"
        "r0.xy = (floatBitsToUint((uintBitsToFloat(r0.xyxx) * uintBitsToFloat(floatBitsToUint(cb0[130]).zwzz)))).xy;",
        1,
    )
    source = source.replace(
        "fragColor = uintBitsToFloat(o0);",
        "fragId = vec4(activeSd < 0.0 ? 1.0 : 0.0, fieldSd < 0.0 ? 1.0 : 0.0, (bestId.x + 40.0) / 255.0, (bestId.y + 40.0) / 255.0);\n"
        "fragColor = uintBitsToFloat(o0);",
    )
    return source


def make_sdf(mask: np.ndarray, span: float) -> tuple[np.ndarray, tuple[float, float]]:
    """距离场，形状内部为负。外侧留出浮雕过渡需要的距离，图案本身仍按 span 缩放。"""
    long_side = max(mask.shape[:2])
    pix = span / long_side
    # 着色器在零等值线外大约 0.03 的距离里做浮雕。贴边的尖角需要这段距离都落在纹理里。
    pad = int(math.ceil(0.045 / pix)) + 2
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    hard = np.where(padded > 16, np.uint8(1), np.uint8(0))
    inside = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 3)
    sdf = ((outside - inside) * pix).astype(np.float32)
    tex_world = (padded.shape[1] * pix, padded.shape[0] * pix)
    return np.ascontiguousarray(np.flipud(sdf)), tex_world


# 与网页 Z 表一致。下标 0 是一档，4 是五档。
LEVELS = (
    {"scale": 0.05, "field1c": 0.0, "noise": 0.1, "flags": 0},
    {"scale": 0.05, "field1c": 0.0, "noise": 0.1, "flags": 0},
    {"scale": 0.05, "field1c": 1.5, "noise": 0.1, "flags": 0},
    {"scale": 0.035, "field1c": 1.5, "noise": 0.1, "flags": 2},
    {"scale": 0.035, "field1c": 1.5, "noise": 0.1, "flags": 4},
)


class SceneRenderer:
    """原版着色器画整幅画面，图形距离场换成当前白图。"""

    def __init__(self, assets: PageAssets, width: int, height: int):
        self.width = width
        self.height = height
        self.ctx = moderngl.create_context(standalone=True, require=330)
        self.program = self.ctx.program(
            vertex_shader=desktop_glsl(assets.vertex),
            fragment_shader=patch_fragment(desktop_glsl(assets.fragment)),
        )
        stone = assets.stone
        if stone.shape[2] == 3:
            stone = cv2.cvtColor(stone, cv2.COLOR_BGR2RGBA)
        elif stone.shape[2] == 4:
            stone = cv2.cvtColor(stone, cv2.COLOR_BGRA2RGBA)
        self.texture = self.ctx.texture((stone.shape[1], stone.shape[0]), 4, np.ascontiguousarray(stone).tobytes())
        self.texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.texture.repeat_x = True
        self.texture.repeat_y = True
        self.shape = self.ctx.texture((4, 4), 1, dtype="f4")
        self.shape.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shape.repeat_x = False
        self.shape.repeat_y = False
        self.vao = self.ctx.vertex_array(self.program, [])
        self.color = self.ctx.texture((width, height), 4)
        self.ids = self.ctx.texture((width, height), 4)
        self.fbo = self.ctx.framebuffer(color_attachments=[self.color, self.ids])
        self.program["t0"].value = 0
        self.program["tShape"].value = 1
        self.program["uHitTest"].value = 0
        self.program["uProbeEnabled"].value = 0
        self.tex_world = (1.0, 1.0)

    def set_shape(self, sdf: np.ndarray, tex_world: tuple[float, float]) -> None:
        if (self.shape.width, self.shape.height) != (sdf.shape[1], sdf.shape[0]):
            self.shape.release()
            self.shape = self.ctx.texture((sdf.shape[1], sdf.shape[0]), 1, dtype="f4")
            self.shape.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.shape.repeat_x = False
            self.shape.repeat_y = False
        self.shape.write(np.ascontiguousarray(sdf).tobytes())
        self.tex_world = (float(tex_world[0]), float(tex_world[1]))

    def render(self, clock: float, x: float, y: float, opacity: float, angle: float, cell: float, level: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        spec = LEVELS[level]
        cb = np.zeros(568, np.float32)
        cb[60:64] = [clock / 20.0, clock, clock * 2.0, clock * 3.0]
        cb[520:524] = [(x - self.width / 2.0) / self.height, (y - self.height / 2.0) / self.height, 5.0, 5.0]
        cb[524:528] = [1.0, 1.0, 1.0, float(opacity)]
        flags = [0.0, 0.0, 0.0, 0.0]
        for bit in (3, 0, 2, 1)[: spec["flags"]]:
            flags[bit] = 1.0
        cb[528:532] = flags
        cb[532:536] = [2.0, spec["field1c"], rng.uniform(-0.675, 0.675), rng.uniform(-0.45, 0.45)]
        cb[536:540] = [rng.uniform(-0.675, 0.675), rng.uniform(-0.45, 0.45), rng.uniform(0.0, math.tau), rng.uniform(0.0, math.tau)]
        # 种类号只占位。轮廓由白图距离场替换。2 是一档里的正方形。
        cb[540:544] = [2.0, spec["noise"], spec["scale"], 0.0]
        parts = (1.0, 2.0, 0.0, 3.0)
        cb[544:548] = [0.0, 0.0, 0.0, parts[int(rng.integers(0, 4))]]
        cb[548:552] = [parts[int(rng.integers(0, 4))], parts[int(rng.integers(0, 4))], parts[int(rng.integers(0, 4))], rng.uniform(1.4, 1.5)]
        cb[552:556] = [rng.uniform(1.4, 1.5), rng.uniform(1.4, 1.5), rng.uniform(1.4, 1.5), 0.0]
        cb[564:568] = [float(self.width), float(self.height), 0.0, 0.0]
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.texture.use(0)
        self.shape.use(1)
        self.program["uTexWorld"].value = self.tex_world
        self.program["uCell"].value = float(cell)
        self.program["uAngle"].value = float(angle)
        self.program["cb0"].write(np.ascontiguousarray(cb).tobytes())
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        color = np.frombuffer(self.fbo.read(components=3, attachment=0, alignment=1), dtype=np.uint8)
        color = np.ascontiguousarray(np.flipud(color.reshape((self.height, self.width, 3))))
        ident = np.frombuffer(self.fbo.read(components=4, attachment=1, alignment=1), dtype=np.uint8)
        ident = np.ascontiguousarray(np.flipud(ident.reshape((self.height, self.width, 4))))
        return cv2.cvtColor(color, cv2.COLOR_RGB2BGR), ident


def reflect(value: float, low: float, high: float) -> float:
    span = high - low
    period = span * 2.0
    modulo = (value - low) % period
    if modulo < 0:
        modulo += period
    if modulo > span:
        modulo = period - modulo
    return low + modulo


def active_center(mode: str, progress: float, rng: np.random.Generator, width: int, height: int, countdown_fraction: float) -> tuple[float, float]:
    cx, cy = width / 2.0, height / 2.0
    if progress <= countdown_fraction:
        return cx, cy
    span = max(1e-6, 1.0 - countdown_fraction)
    along = (progress - countdown_fraction) / span
    margin = 36.0
    if mode == "perimeter":
        left, top, right, bottom = margin, margin, width - margin, height - margin
        loop = 2.0 * ((right - left) + (bottom - top))
        distance = along * loop
        edges = (
            (right - left, 0.0, left, top),
            (bottom - top, math.pi / 2.0, right, top),
            (right - left, math.pi, right, bottom),
            (bottom - top, 3.0 * math.pi / 2.0, left, bottom),
        )
        # 从随机一条边的起点出发，沿矩形走
        start = int(rng.integers(0, 4))
        remaining = distance
        x, y = (left, top)
        for step in range(4):
            length, _, ex, ey = edges[(start + step) % 4]
            if step == 0:
                x, y = ex, ey
            if remaining <= length:
                direction = (start + step) % 4
                if direction == 0:
                    return x + remaining, y
                if direction == 1:
                    return x, y + remaining
                if direction == 2:
                    return x - remaining, y
                return x, y - remaining
            remaining -= length
            direction = (start + step) % 4
            if direction == 0:
                x, y = right, top
            elif direction == 1:
                x, y = right, bottom
            elif direction == 2:
                x, y = left, bottom
            else:
                x, y = left, top
        return x, y
    if mode == "radial":
        angle = float(rng.uniform(0.0, math.tau))
        radius = along * float(rng.uniform(140.0, 280.0))
        return (
            min(max(cx + math.cos(angle) * radius, margin), width - margin),
            min(max(cy + math.sin(angle) * radius, margin), height - margin),
        )
    angle = float(rng.uniform(0.0, math.tau))
    distance = along * float(rng.uniform(600.0, 1400.0))
    return (
        reflect(cx + math.cos(angle) * distance, margin, width - margin),
        reflect(cy + math.sin(angle) * distance, margin, height - margin),
    )


def opacity_at(progress: float, countdown_fraction: float, fade_fraction: float) -> float:
    if progress < countdown_fraction:
        return 1.0
    fade_end = min(1.0, countdown_fraction + fade_fraction)
    if progress >= fade_end:
        return 0.0
    return 1.0 - (progress - countdown_fraction) / max(1e-6, fade_end - countdown_fraction)


def mask_box(mask, pad, width, height, min_pixels):
    ys, xs = np.nonzero(mask)
    if xs.size < min_pixels:
        return None
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(width, int(xs.max()) + 1 + pad)
    y1 = min(height, int(ys.max()) + 1 + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return (x0, y0, x1, y1)


def boxes_from_ids(ident, pad, min_pixels):
    height, width = ident.shape[:2]
    boxes = []
    active = mask_box(ident[:, :, 0] > 127, pad, width, height, min_pixels)
    if active is not None:
        boxes.append(active)
    field = ident[:, :, 1] > 127
    if not np.any(field):
        return boxes
    keys = np.where(field, ident[:, :, 2].astype(np.int32) * 256 + ident[:, :, 3].astype(np.int32), -1)
    for key in np.unique(keys):
        if key < 0:
            continue
        box = mask_box(keys == key, pad, width, height, min_pixels)
        if box is not None:
            boxes.append(box)
    return boxes




def blit_countdown(canvas: np.ndarray, frame: CountdownFrame) -> None:
    image = frame.image
    height, width = canvas.shape[:2]
    x0 = max(0, frame.x)
    y0 = max(0, frame.y)
    x1 = min(width, frame.x + image.shape[1])
    y1 = min(height, frame.y + image.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - frame.x, y0 - frame.y
    crop = image[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    if float(alpha.max()) <= 0:
        return
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    region = region * (1.0 - alpha) + crop[:, :, :3].astype(np.float32) * alpha
    canvas[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)


def yolo_line(class_id: int, box: tuple[int, int, int, int], width: int, height: int) -> str:
    x0, y0, x1, y1 = box
    cx = ((x0 + x1) / 2.0) / width
    cy = ((y0 + y1) / 2.0) / height
    bw = (x1 - x0) / width
    bh = (y1 - y0) / height
    cx = min(1.0, max(0.0, cx))
    cy = min(1.0, max(0.0, cy))
    bw = min(1.0, max(0.0, bw))
    bh = min(1.0, max(0.0, bh))
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def reset_output(output: Path) -> None:
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            directory = output / kind / split
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)


def build_image(renderer: SceneRenderer, rng: np.random.Generator, config: dict, countdown: list[CountdownFrame], class_id: int) -> tuple[np.ndarray, list[str], dict]:
    width, height = int(config["width"]), int(config["height"])
    progress = float(rng.random())
    mode = ("bounce", "perimeter", "radial")[int(rng.integers(0, 3))]
    opacity = opacity_at(progress, config["countdown_fraction"], config["fade_fraction"])
    turns = float(rng.uniform(config["spin_turns"][0], config["spin_turns"][1]))
    angle = float(rng.uniform(0.0, math.tau)) + progress * turns * math.tau
    center = active_center(mode, progress, rng, width, height, config["countdown_fraction"])
    span = float(config["span"])
    cell = span * float(rng.uniform(config["cell_mul"][0], config["cell_mul"][1]))
    clock = float(rng.uniform(0.0, 30.0))
    level = int(config["level"]) - 1
    canvas, ident = renderer.render(clock, center[0], center[1], opacity, angle, cell, level, rng)
    labels = [
        yolo_line(class_id, box, width, height)
        for box in boxes_from_ids(ident, int(config["box_pad"]), int(config["min_pixels"]))
    ]
    countdown_index = ""
    if progress < config["countdown_fraction"] and countdown:
        index = min(len(countdown) - 1, int(progress / config["countdown_fraction"] * len(countdown)))
        blit_countdown(canvas, countdown[index])
        countdown_index = str(index)
    meta = {
        "progress": f"{progress:.4f}",
        "opacity": f"{opacity:.4f}",
        "motion": mode if progress >= config["countdown_fraction"] else "center",
        "countdown": countdown_index,
        "instances": str(len(labels)),
    }
    return canvas, labels, meta


def write_dataset(config: dict) -> None:
    page = resolve(config["page"])
    white_dir = resolve(config["white_dir"])
    index_path = resolve(config["index"])
    output = resolve(config["output"])
    if not page.is_file():
        raise RuntimeError(f"找不到网页 {page}")

    level = int(config["level"])
    if level < 1 or level > 5:
        raise RuntimeError("level 只能是 1 到 5，1 是一档")
    print(f"读取网页素材，按{('一','二','三','四','五')[level - 1]}档生成", flush=True)
    assets = load_page(page)
    classes = load_classes(index_path, white_dir, int(config["max_classes"]))
    if not classes:
        raise RuntimeError("没有类别")

    rng = np.random.default_rng(int(config["seed"]))
    print("编译着色器", flush=True)
    renderer = SceneRenderer(assets, int(config["width"]), int(config["height"]))
    reset_output(output)

    manifest_path = output / "manifest.csv"
    usable = [shape for shape in classes if shape["mask"] is not None]
    total = len(usable) * (int(config["train_per_class"]) + int(config["val_per_class"]))
    done = 0
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=["split", "image", "class_id", "class_name", "file", "progress", "opacity", "motion", "countdown", "instances"],
        )
        writer.writeheader()
        for shape in classes:
            if shape["mask"] is None:
                continue
            renderer.set_shape(*make_sdf(shape["mask"], float(config["span"])))
            for split, count in (("train", int(config["train_per_class"])), ("val", int(config["val_per_class"]))):
                for index in range(count):
                    canvas, labels, meta = build_image(renderer, rng, config, assets.countdown, shape["id"])
                    stem = f"c{shape['id']:03d}_{split[0]}{index:02d}"
                    image_rel = f"images/{split}/{stem}.jpg"
                    label_rel = f"labels/{split}/{stem}.txt"
                    cv2.imwrite(str(output / image_rel), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(config["jpeg_quality"])])
                    (output / label_rel).write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
                    writer.writerow({
                        "split": split,
                        "image": image_rel,
                        "class_id": shape["id"],
                        "class_name": shape["name"],
                        "file": shape["name"],
                        "progress": meta["progress"],
                        "opacity": meta["opacity"],
                        "motion": meta["motion"],
                        "countdown": meta["countdown"],
                        "instances": meta["instances"],
                    })
                    done += 1
                    if done % 100 == 0 or done == total:
                        print(f"图片 {done}/{total}", flush=True)

    names = ["?"] * (max(shape["id"] for shape in classes) + 1)
    for shape in classes:
        names[shape["id"]] = shape["name"]
    name_lines = "\n".join(f"  {index}: {name}" for index, name in enumerate(names))
    yaml_text = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(names)}\n"
        "names:\n"
        f"{name_lines}\n"
    )
    (output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"写好 {output} ，{len(usable)} 类有图，标签类别共 {len(names)}，{total} 张", flush=True)


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    mapping = {
        "max_classes": args.max_classes,
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "seed": args.seed,
        "output": args.output,
    }
    for key, value in mapping.items():
        if value is not None:
            config[key] = value
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="从白图和滑鼠土堆底生成 YOLO 检测集")
    parser.add_argument("--config", type=Path, default=ROOT / "gen_config.yaml")
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--train-per-class", type=int, default=None)
    parser.add_argument("--val-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    config = apply_overrides(load_config(args.config), args)
    required = [
        "page", "white_dir", "index", "output", "width", "height", "seed",
        "max_classes", "train_per_class", "val_per_class", "level", "span", "cell_mul",
        "countdown_fraction", "fade_fraction", "spin_turns", "box_pad", "min_pixels", "jpeg_quality",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise SystemExit("配置缺少 " + ", ".join(missing))
    write_dataset(config)


if __name__ == "__main__":
    main()
