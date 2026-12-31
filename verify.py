"""探索結果、駒の実体、物理軌道、集計を保存済みファイルから再検証する。"""

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

import robot
import solve
from plan import make_plan


def require(test, message):
    if not test:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def aligned(q, op):
    # MuJoCo の自由関節の四元数は w,x,y,z の順。駒の先端は +Y、表面の法線は +Z。
    w, x, y, z = q[3:7]
    theta = math.atan2(-2 * (x * y - w * z), 1 - 2 * (x * x + z * z))
    diff = math.degrees(math.remainder(theta - math.pi * op["color"], 2 * math.pi))
    normal = 1 - 2 * (x * x + y * y)
    error_mm = 1000 * math.dist(q[:2], op["dst"])
    require(error_mm <= 2 and abs(q[2] - 0.004) < 0.0005, f"{op['piece']} の位置が範囲外")
    require(abs(diff) < 5, f"{op['piece']} の向きが範囲外")
    require(
        normal * (-1 if op["promoted"] else 1) > math.cos(math.radians(5)),
        f"{op['piece']} の表裏または傾斜が不正",
    )
    return error_mm, abs(diff)


def check_trial(log, ops, model, pieces, offsets, observations=None):
    states = log["qpos"]
    force = log["force"]
    phase, op_index, stage = log["phase"], log["op"], log["stage"]
    n = len(states)
    require(n > 1 and states.shape == (n, model.nq) and force.shape == (n, 2), "軌道の形状が不正")
    require(
        all(x.shape == (n,) for x in (phase, op_index, stage))
        and np.isfinite(states).all()
        and np.isfinite(force).all(),
        "軌道に欠損がある",
    )
    require(
        phase[0] == "ready" and phase[-1] == "done" and np.isclose(float(log["dt"]), 0.01),
        "開始、完了または記録周期が不正",
    )
    require(
        np.array_equal(np.unique(op_index), np.arange(-1, len(ops)))
        and np.all(np.diff(op_index) >= 0),
        "把持の順序が不正",
    )
    traces = {}
    for piece in pieces:
        if not piece["dynamic"]:
            continue
        name = piece["id"]
        a = model.joint("j" + name).qposadr[0]
        q = states[:, a : a + 7]
        traces[name] = q
        pos, quat = robot.initial_pose(piece, offsets.get(name, (0.0, 0.0, 0.0)))
        require(
            math.dist(q[0, :3], pos) < 0.0005 and abs(np.dot(quat, q[0, 3:])) > 0.9999,
            f"{name} の初期配置が異なる",
        )
        require(np.allclose(np.linalg.norm(q[:, 3:], axis=1), 1, atol=1e-5), "四元数が不正")
        require(
            np.max(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1)) < 0.025,
            f"{name} の位置が不連続",
        )
    latest = {}
    metrics = []
    for i, op in enumerate(ops):
        name = op["piece"]
        cut = op_index == i
        require(np.all(stage[cut] == op["ply"]), f"操作 {i} の手数が不一致")
        phases = phase[cut]
        order = list(phases[np.r_[True, phases[1:] != phases[:-1]]])
        expected = ["approach", "lower", "grip", "lift"]
        if op["yaw"] or op["flip"]:
            expected.append("rotate")
        expected += ["carry", "place", "release", "withdraw", "verify"]
        if observations is not None:
            events = [e for e in observations if e["op"] == i]
            if len(events) == 4:
                expected += [p for p in expected if p != "rotate"]
            require(len(events) in (2, 4), "観測回数が不正")
            ends = np.flatnonzero(cut & (phase == "verify") & (np.roll(phase, -1) != "verify"))
            require(len(ends)*2 == len(events), "再把持工程が不一致")
            source = np.flatnonzero(cut)[0]-1
            for j, dest in enumerate(ends):
                for event, frame, center in (
                    (events[2*j], source, op["dst"] if j else op["src"]),
                    (events[2*j+1], dest, op["dst"]),
                ):
                    delta = (traces[name][frame,:2]-center)*1000
                    est = [event["x_mm"], event["y_mm"]]
                    require(abs(event["true_mm"]-np.linalg.norm(delta)) < .02
                            and abs(event["residual_mm"]-math.dist(delta, est)) < .02,
                            "画像の評価値と軌道が不一致")
                source = dest
        if i == len(ops) - 1:
            expected += ["home", "done"]
        require(order == expected, f"操作 {i} の工程が不正")
        start = np.flatnonzero(cut)[0] - 1
        end = np.flatnonzero(cut & (phase == "verify"))[-1]
        q = traces[name]
        carry = cut & (phase == "carry")
        require(
            np.min(q[carry, 2]) > 0.034 and np.max(force[carry].mean(axis=1)) > 0.02,
            f"操作 {i} の持ち上げまたは把持力が不足",
        )
        if "contact" in log:
            require(np.all(log["contact"][carry]), "運搬中の両指の接触が不足")
        require(math.dist(q[start, :2], op["src"]) < 0.0065, f"操作 {i} の移動元が違う")
        error, yaw = aligned(q[end], op)
        other = max(
            (math.dist(v[start, :2], v[end, :2]) * 1000 for k, v in traces.items() if k != name),
            default=0.0,
        )
        require(other < 1.0, f"操作 {i} で他駒が動いた")
        metrics.append((error, yaw, other))
        latest[name] = op
    for name, trace in traces.items():
        if name in latest:
            aligned(trace[-1], latest[name])
        else:
            require(
                math.dist(trace[0, :3], trace[-1, :3]) < 0.001
                and abs(np.dot(trace[0, 3:], trace[-1, 3:])) > math.cos(math.radians(2.5)),
                f"{name} の最終配置が変化した",
            )
    return metrics


def check_benchmark(out, plan):
    count = plan["trials"]
    ops = plan["ops"]
    if not count:
        require(
            not any((out / n).exists() for n in ("benchmark.csv", "summary.csv")),
            "試行回数 0 の結果に別の比較実験が混在している",
        )
        return
    trials = read_csv(out / "benchmark.csv")
    summary = read_csv(out / "summary.csv")
    require(len(trials) == len(robot.MODES) * count * len(ops), "試行数と把持回数が不一致")
    for j, r in enumerate(trials):
        case, idx = divmod(j, len(ops))
        t, mode = divmod(case, len(robot.MODES))
        op = ops[idx]
        require(
            int(r["trial"]) == t + 1
            and int(r["seed"]) == plan["seed"] + t
            and r["mode"] == robot.MODES[mode]
            and int(r["op"]) == idx
            and r["piece"] == op["piece"]
            and r["usi"] == op["usi"]
            and r["success"] in ("0", "1"),
            "比較実験の行が不正",
        )
    require(len(summary) == len(robot.MODES), "集計行が不足")
    for item, expected in zip(summary, robot.summarize(trials, len(ops))):
        for key, val in expected.items():
            ok = (item[key] == val) if key == "mode" else np.isclose(float(item[key]), val)
            require(ok, f"集計が不一致 {key}")


def check_images(out, plan):
    from PIL import Image
    import camera
    import vision
    learner = vision.train()
    events = json.loads((out / "observations.json").read_text())
    cursor = 0
    for i, op in enumerate(plan["ops"]):
        for attempt in (1, 2):
            for phase in ("before", "after"):
                require(cursor < len(events), "画像記録の欠落")
                e = events[cursor]
                cursor += 1
                file = f"{i:02d}-{attempt}-{phase}.png"
                require((e["op"], e["attempt"], e["phase"], e["image"]) ==
                        (i, attempt, phase, file) and "stop" not in e, "観測順または停止記録が不正")
                center = op["src"] if phase == "before" and attempt == 1 else op["dst"]
                with Image.open(out / file) as image:
                    est = camera.measure(np.asarray(image), center, plan["mode"], learner)
                require(np.allclose(est, [e["x_mm"], e["y_mm"]]) and
                        np.isclose(e["seen_mm"], np.linalg.norm(est)), "保存画像の推定値が不一致")
            if e["seen_mm"] <= 2:
                break
        else:
            raise ValueError("再検査で基準外")
    require(cursor == len(events), "余分な画像記録")
    return events


def check(out=robot.OUT, quiet=False):
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text(encoding="utf8"))
    tsume = plan.get("tsume", False)
    result = solve.analyze(plan["sfen"], tsume=tsume)
    line = solve.select_line(result, *plan["line"])
    require(
        dict(result, selected=line)
        == json.loads((out / "analysis.json").read_text(encoding="utf8")),
        "保存された探索結果が不一致",
    )
    rebuilt = make_plan(result["sfen"], line, tsume=tsume)
    require(rebuilt.get("omitted_drops") == plan.get("omitted_drops"), "合駒の扱いが不一致")
    for key, value in rebuilt.items():
        require(plan[key] == value, f"計画の再生成結果が不一致 {key}")
    model = mj.MjModel.from_xml_string(robot.model_xml(plan))
    offsets = robot.scenario(plan, plan["seed"], plan["jitter_mm"], plan["tilt_deg"])
    with np.load(out / "run.npz", allow_pickle=False) as log:
        require(
            str(log["sfen"]) == plan["sfen"] and log["usi"].tolist() == line, "局面、棋譜が不一致"
        )
        observations = check_images(out, plan) if plan.get("camera") else None
        metrics = check_trial(log, plan["ops"], model, plan["pieces"], offsets, observations)
    moves = read_csv(out / "moves.csv")
    require(len(moves) == len(plan["ops"]), "物理操作数が不一致")
    for i, (r, op, values) in enumerate(zip(moves, plan["ops"], metrics)):
        require(
            int(r["op"]) == i
            and r["success"] == "1"
            and r["face_ok"] == "1"
            and all(r[k] == str(op[k]) for k in ("usi", "piece", "action", "ply"))
            and all(int(r[k]) == int(op[k]) for k in ("flip", "yaw"))
            and float(r["carry_mm"]) > 30,
            f"操作 {i} の未成功または記録不一致",
        )
        for key, value in zip(("error_mm", "yaw_deg", "other_mm"), values):
            require(abs(float(r[key]) - value) < 0.02, f"操作 {i} の {key} が記録と不一致")
    check_benchmark(out, plan)
    if not quiet:
        print("詰み、全操作、物理軌道、集計を確認", *line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=robot.OUT)
    try:
        check(parser.parse_args().out)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
