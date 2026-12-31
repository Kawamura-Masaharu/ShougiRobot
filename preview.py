"""任意の選択手順の物理ログを映像化する。右の盤面は棋譜による説明図。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import mujoco as mj
import numpy as np
import shogi
from PIL import Image, ImageDraw, ImageFont

from robot import model_xml

W, H, VIEW, TOP, SCENE = 1280, 720, 866, 78, 552
INK = "#162A40"
PAPER = "#FAF8F1"
SOFT = "#BDD0D9"
MUTE = "#566979"
TEAL = "#006F65"
LIGHT = "#6EDCC8"
AMBER = "#FFBF73"
HOT = "#A23622"
RANKS = "一二三四五六七八九"
PHASES = {
    "ready": "初形を確認",
    "approach": "駒の上へ移動",
    "lower": "指を下ろす",
    "grip": "駒をつかむ",
    "lift": "持ち上げる",
    "carry": "運搬",
    "rotate": "回転",
    "place": "駒を下ろす",
    "release": "指を開く",
    "withdraw": "指を上げる",
    "verify": "着手を確認",
    "home": "待機位置へ戻る",
    "done": "詰みを確認",
}
LONG_NAMES = {"+S": "成銀", "+N": "成桂", "+L": "成香"}


@lru_cache(None)
def font(size, bold=False, serif=False):
    family = "Serif" if serif else "Sans"
    filename = "Noto" + family + "CJK-" + ("Bold" if bold else "Regular") + ".ttc"
    for name in (
        os.environ.get("SHOGI_FONT"),
        "/usr/share/fonts/opentype/noto/" + filename,
        filename,
        "C:/Windows/Fonts/yumin.ttf",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    ):
        if name:
            try:
                return ImageFont.truetype(name, size=size)
            except OSError:
                continue
    raise SystemExit("fonts-noto-cjk を導入するか SHOGI_FONT に日本語フォントを指定してください。")


def put(g, x, y, text, size, color=INK, bold=False, anchor="lm", serif=False, limit=None):
    face = font(size, bold, serif)
    if limit and face.getlength(text) > limit:
        face = font(max(10, math.floor(size * limit / face.getlength(text))), bold, serif)
    g.text((x, y), text, fill=color, font=face, anchor=anchor)


def asset_model(plan):
    """表と裏の駒字を物体に取り付ける。反転は記録された駒の姿勢だけで表現する。"""
    xml = model_xml(plan)
    assets = {}
    for tile in plan["pieces"]:
        face_xml = []
        base = shogi.Piece.from_symbol(tile["kind"].upper()).piece_type
        for reverse, kind in enumerate((base, shogi.PIECE_PROMOTED[base])):
            if not kind:
                continue
            tag = f"glyph{kind}"
            path = tag + ".png"
            if path not in assets:
                face = Image.new("RGB", (256, 256), (248, 176, 88))
                put(
                    ImageDraw.Draw(face),
                    128,
                    130,
                    shogi.PIECE_JAPANESE_SYMBOLS[kind],
                    194,
                    "#B12012" if reverse else "#170F07",
                    True,
                    "mm",
                    True,
                )
                png = BytesIO()
                face.save(png, format="PNG")
                assets[path] = png.getvalue()
                xml = xml.replace(
                    "</asset>",
                    f'<texture type="2d" name="{tag}" file="{path}"/>'
                    f'<material name="{tag}" texture="{tag}" specular="0"/></asset>',
                )
            # The back is rotated around local Y so the glyph still points towards the tip.
            z, quat = ("-.004035", "0 0 1 0") if reverse else (".004035", "1 0 0 0")
            face_xml.append(
                f'<geom type="box" size=".01145 .01145 .00002" pos="0 -.0016 {z}" '
                f'quat="{quat}" material="{tag}" contype="0" conaffinity="0" mass="0"/>'
            )
        placeholder = f"<!--faces_{tile['id']}-->"
        if placeholder not in xml:
            raise ValueError("駒の表示面を特定できません " + tile["id"])
        xml = xml.replace(placeholder, "".join(face_xml))
    return mj.MjModel.from_xml_string(xml, assets=assets)


def move_text(board, move):
    """先後、着手前の駒種、成・不成・打を表示。移動元の補足は USI で併記。"""
    col = board.turn
    mark = "▲" if col == shogi.BLACK else "△"
    rank, file = divmod(move.to_square, 9)
    target = "９８７６５４３２１"[file] + RANKS[rank]
    if move.drop_piece_type:
        return mark + target + shogi.PIECE_JAPANESE_SYMBOLS[move.drop_piece_type] + "打"
    p = board.piece_at(move.from_square)
    glyph = LONG_NAMES.get(p.symbol().upper(), p.japanese_symbol())
    optional = any(
        shogi.can_promote(s, p.piece_type, col) for s in (move.from_square, move.to_square)
    )
    suffix = "成" if move.promotion else ("不成" if optional else "")
    return mark + target + glyph + suffix


def hand_text(board, color):
    hand = board.pieces_in_hand[color]
    symbols = [
        shogi.ROOK,
        shogi.BISHOP,
        shogi.GOLD,
        shogi.SILVER,
        shogi.KNIGHT,
        shogi.LANCE,
        shogi.PAWN,
    ]
    return (
        " ".join(
            shogi.PIECE_JAPANESE_SYMBOLS[k] + (str(hand[k]) if hand[k] > 1 else "")
            for k in symbols
            if hand[k]
        )
        or "なし"
    )


@lru_cache(None)
def glyph(piece_type, color):
    # Oversample the pentagon to keep its outline smooth at 720p.
    img = Image.new("RGBA", (144, 144))
    g = ImageDraw.Draw(img)
    g.polygon(
        [(72, 4), (123, 21), (133, 137), (11, 137), (21, 21)],
        fill="#FFE1A5",
        outline="#76502D",
        width=4,
    )
    p = shogi.Piece(piece_type, color)
    put(g, 72, 74, p.japanese_symbol(), 99, HOT if p.is_promoted() else INK, True, "mm", True)
    if color == shogi.WHITE:
        img = img.transpose(Image.Transpose.ROTATE_180)
    return img.resize((36, 36), Image.Resampling.LANCZOS)


def board_panel(boards, moves, ply, finished, omitted=False):
    """上段は盤面と持駒、下段は選んだ手順。手が完了するまで着手前の状態を保つ。"""
    b = boards[finished]
    panel = Image.new("RGB", (W - VIEW, H), PAPER)
    draw = ImageDraw.Draw(panel)
    put(draw, 27, 36, "棋譜による説明図", 22, INK, True)
    label = f"{finished} 手目まで" if finished else "初形"
    if finished == len(moves):
        label = "詰み（無駄合省略）" if omitted else "詰み"
    put(draw, W - VIEW - 27, 36, label, 20, TEAL, True, "rm")
    x0, y0, pitch = 25, 92, 38
    dest = moves[ply - 1].to_square if ply else None
    src = moves[ply - 1].from_square if ply and finished < ply else None
    for i in range(9):
        put(draw, x0 + pitch * i + pitch / 2, y0 - 17, str(9 - i), 16, MUTE, False, "mm")
        put(draw, x0 + pitch * 9 + 20, y0 + pitch * i + pitch / 2, RANKS[i], 16, MUTE, False, "mm")
    for square in shogi.SQUARES:
        r, c = divmod(square, 9)
        x, y = x0 + pitch * c, y0 + pitch * r
        fill = "#F7E9CF"
        if square == dest:
            fill = "#FFA768"
        elif square == src:
            fill = "#9BDFD2"
        draw.rectangle((x, y, x + pitch, y + pitch), fill=fill, outline="#A68A6B")
        p = b.piece_at(square)
        if p:
            icon = glyph(p.piece_type, p.color)
            panel.paste(icon, (x + 1, y + 1), icon)
    for i in (3, 6):
        for j in (3, 6):
            x, y = x0 + i * pitch, y0 + j * pitch
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#694B2B")
    for color, y in [(shogi.BLACK, 459), (shogi.WHITE, 489)]:
        put(draw, 26, y, "先手" if color == shogi.BLACK else "後手", 16, MUTE, True)
        put(draw, 79, y, hand_text(b, color), 18, INK, limit=310)
    draw.line((26, 513, W - VIEW - 26, 513), fill="#BBC5C4")
    for i, mv in enumerate(moves):
        y = 551 + i * 60
        active = i + 1 == ply
        if active:
            draw.rounded_rectangle((15, y - 27, W - VIEW - 16, y + 27), radius=6, fill=TEAL)
        put(draw, 35, y, str(i + 1), 17, PAPER if active else MUTE, True)
        put(draw, 74, y, move_text(boards[i], mv), 24, PAPER if active else INK, True, limit=205)
        put(draw, 377, y, mv.usi(), 18, PAPER if active else MUTE, False, "rm")
    return panel


def tracking(m, qpos, dt, ops, phases, indices):
    """Follow the gripper with a smoothly filtered target, holding the last target for the finale."""
    xy = qpos[:, [int(m.joint(k).qposadr[0]) for k in ("X", "Y")]].copy()
    # Keep the first source and final placement in view while the tool is parked.
    start = int(np.argmax(phases == "lower"))
    xy[:start] = ops[0]["src"][:2]
    xy[np.isin(phases, ("home", "done"))] = ops[-1]["dst"][:2]
    for i, op in enumerate(ops):
        xy[(indices == i) & (phases == "verify")] = op["dst"]
    for _ in range(3):
        radius = max(1, round(0.23 / dt))
        kernel = np.ones(radius * 2 + 1) / (radius * 2 + 1)
        for axis in range(2):
            xy[:, axis] = np.convolve(
                np.pad(xy[:, axis], radius, mode="edge"), kernel, mode="valid"
            )
    return xy


def action_text(op, phase, kinds):
    if not op or phase in ("home", "ready", "done"):
        return "三手詰め", PHASES.get(phase, phase)
    symbol = ("+" if op["was_promoted"] else "") + kinds[op["piece"]]
    name = LONG_NAMES.get(symbol, shogi.Piece.from_symbol(symbol).japanese_symbol())
    if symbol == "R":
        name = "飛車"
    action = {"capture": name + "を取る", "drop": name + "を打つ", "move": name + "の移動"}[
        op["action"]
    ]
    if op["action"] == "move" and op["flip"]:
        action = name + "の移動・成り"
    text = PHASES.get(phase, phase)
    if phase == "rotate":
        text = "駒を裏返す" if op["flip"] else "向きを変える"
        if op["was_promoted"] and op["flip"]:
            text = "成駒を元に戻す"
    if phase == "carry":
        text = {"capture": "駒台へ運ぶ", "drop": "盤上へ運ぶ", "move": "盤上を移動"}[op["action"]]
    if phase == "verify" and op["action"] == "capture":
        text = "駒台を確認"
    return f"{op['ply']} 手目　{action}", text


def render(out=Path("out"), fps=20):
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    with np.load(out / "run.npz", allow_pickle=False) as raw:
        qs, forces, stages, phases, indices = (
            raw[k] for k in ("qpos", "force", "stage", "phase", "op")
        )
        dt = float(raw["dt"])
        if raw["usi"].tolist() != plan["line"] or str(raw["sfen"]) != plan["sfen"]:
            raise ValueError("棋譜と物理ログが一致しません。")
    ops = plan["ops"]
    kinds = {p["id"]: p["kind"] for p in plan["pieces"]}
    with (out / "moves.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(ops) or any(int(row["success"]) != 1 for row in rows):
        raise ValueError("物理操作が成功していません。moves.csv を確認してください。")
    if not 1 <= fps <= 60:
        raise ValueError("--fps は 1〜60 の整数を指定してください。")
    boards = [shogi.Board(s) for s in plan["states"]]
    moves = [shogi.Move.from_usi(x) for x in plan["line"]]
    panels = lru_cache(None)(
        lambda ply, n: board_panel(boards, moves, ply, n, plan.get("omitted_drops", False))
    )
    last_per_ply = {int(op["ply"]): i for i, op in enumerate(ops)}
    last_release = {i: np.flatnonzero((indices == i) & (phases == "release"))[-1]
                    for i in range(len(ops))}
    target = out / "ShogiRobot_preview.mp4"
    m = asset_model(plan)
    d = mj.MjData(m)
    center = tracking(m, qs, dt, ops, phases, indices)
    # Fixed optical axes; update the camera, not the physical joints, during playback.
    camera = m.camera("main")
    camera.fovy[0] = 35
    elevation = math.radians(50)
    camera.quat[:] = [
        math.cos((math.pi / 2 - elevation) / 2),
        math.sin((math.pi / 2 - elevation) / 2),
        0,
        0,
    ]
    nframes = math.ceil(len(qs) * dt * fps)
    # Encode to a temporary file so a failed render cannot overwrite a previous good movie.
    with tempfile.TemporaryDirectory(dir=out) as temp:
        video = Path(temp) / target.name
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with (
            mj.Renderer(m, width=VIEW, height=SCENE) as renderer,
            subprocess.Popen(command, stdin=subprocess.PIPE) as pipe,
        ):
            for frame in range(nframes):
                ix = min(round(frame / fps / dt), len(qs) - 1)
                d.qpos[:] = qs[ix]
                phase, stage, i = str(phases[ix]), int(stages[ix]), int(indices[ix])
                op = ops[i] if i >= 0 else None
                finished = max(0, stage - 1)
                if phase in ("home", "done"):
                    stage = finished = len(moves)
                elif phase in ("withdraw", "verify") and i == last_per_ply.get(stage) and ix > last_release[i]:
                    finished = stage
                x, y = center[ix]
                distance = 0.386
                camera.pos[:] = [
                    x,
                    y - distance * math.cos(elevation),
                    0.037 + distance * math.sin(elevation),
                ]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera="main")
                image = Image.new("RGB", (W, H), INK)
                image.paste(Image.fromarray(renderer.render()), (0, TOP))
                image.paste(panels(stage, finished), (VIEW, 0))
                draw = ImageDraw.Draw(image)
                put(draw, 26, 38, "将棋ロボット", 28, PAPER, True)
                action, status = action_text(op, phase, kinds)
                if op and phase not in ("home", "done"):
                    action += "  /  " + op["piece"]
                put(draw, 252, 39, action, 22, AMBER, True, limit=270)
                put(draw, VIEW - 28, 38, status, 26, LIGHT, True, "rm", limit=310)
                z = max(0, (d.body(op["piece"]).xpos[2] - 0.004) * 1000) if op else 0.0
                force = np.mean(np.abs(forces[ix]))
                for x0, title, value in [
                    (28, "持ち上げ量", f"{z:.1f} mm"),
                    (311, "平均駆動力", f"{force:.2f} N"),
                    (616, "経過時間", f"{ix * dt:.1f} s"),
                ]:
                    put(draw, x0, 671, title, 17, SOFT)
                    put(draw, x0 + 108, 671, value, 23, PAPER, True)
                width = max(1, round(VIEW * (frame + 1) / nframes))
                draw.rectangle((0, H - 5, width - 1, H - 1), fill=LIGHT)
                pipe.stdin.write(image.tobytes())
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("FFmpeg が終了コード 0 を返しませんでした。")
        video.replace(target)
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()
    render(args.out, args.fps)
