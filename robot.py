"""Physical three-ply shogi experiment. Units in the controller are SI."""

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

import solve
from plan import make_plan

BASE = Path(__file__).resolve().parent
OUT = BASE / "out"

DT = 0.001
OPEN, CLOSE, LOW, LIFT = 0.0185, 0.0128, 0.0043, 0.056
START = [0.0, 0.224, 0.098, 0.0, OPEN, OPEN, 0.0, 0.0]
# 直動 XYZ、手首ヨー、左右指、左右同期パッドの回転。パッドはどちらも同じ向きに駆動する。


def model_xml(plan):
    verts = " ".join(
        f"{x} {y} {z}"
        for z in [-0.004, 0.004]
        for x, y in [
            (-0.0125, -0.014),
            (0.0125, -0.014),
            (0.0125, 0.010),
            (0, 0.014),
            (-0.0125, 0.010),
        ]
    )
    xml = f"""<mujoco model="Shogi">
    <compiler angle="radian"/>
    <option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="15" iterations="40" tolerance="1e-10"/>
    <visual><global offwidth="1920" offheight="1080"/>
      <map znear=".005"/><quality shadowsize="2048" offsamples="4"/>
      <headlight ambient=".38 .38 .39" diffuse=".46 .46 .48" specular=".23 .23 .23"/>
    </visual>
    <default><geom contype="0" conaffinity="0" solref=".004 1" solimp=".96 .99 .001" friction=".8 .002 .0002" />
      <default class="hit"><geom contype="1" conaffinity="1"/></default>
    </default>
    <asset><mesh name="tile" vertex="{verts}"/>
      <material name="metal" rgba=".53 .65 .75 1" specular=".48"/>
      <material name="teal" rgba=".02 .54 .55 1"/>
      <material name="honey" rgba=".98 .69 .34 1"/>
    </asset>
    <worldbody>
      <light pos="-.17 -.27 .66" dir=".35 .55 -1" cutoff="55" diffuse=".65 .62 .57" specular=".25 .25 .25"/>
      <light pos=".34 .22 .36" dir="-.3 -.4 -1" castshadow="false" diffuse=".28 .30 .35"/>
      <camera name="main" pos="0 -.393 .624" xyaxes="1 0 0 0 .85 .53" fovy="42"/>
      <geom type="plane" size="1 1 .02" pos="0 0 -.035" rgba=".07 .115 .16 1"/>
      <geom class="hit" name="support" type="plane" size="0 0 .02" rgba="0 0 0 0"/>
      <geom name="board" type="box" pos="0 0 -.016" size=".19 .19 .016" rgba=".82 .535 .263 1"/>
      <geom type="box" pos="0 0 -.033" size=".187 .187 .002" rgba=".41 .21 .1 1"/>
      <geom name="tray0" type="box" pos=".306 0 -.016" size=".10 .184 .016" rgba=".73 .48 .25 1"/>
      <geom name="tray1" type="box" pos="-.306 0 -.016" size=".10 .184 .016" rgba=".73 .48 .25 1"/>
    """
    for i in range(10):
        x = (i - 4.5) * 0.04
        for axis in (0, 1):
            xy = [0.0, 0.0]
            xy[axis] = x
            wh = [0.18025, 0.18025]
            wh[axis] = 0.00032
            xml += f'<geom type="box" pos="{xy[0]} {xy[1]} .000015" size="{wh[0]} {wh[1]} .00002" rgba=".19 .10 .04 1"/>'
    for x in (-0.06, 0.06):
        for y in (-0.06, 0.06):
            xml += f'<geom type="cylinder" pos="{x} {y} .00005" size=".0016 .00004" rgba=".14 .08 .03 1"/>'
    xml += """
     <body name="carriage" gravcomp="1">
      <joint name="X" type="slide" axis="1 0 0"/>
      <joint name="Y" type="slide" axis="0 1 0"/>
      <joint name="Z" type="slide" axis="0 0 1"/>
      <joint name="yaw" type="hinge" axis="0 0 1" armature=".0003"/>
      <inertial pos="0 0 .044" mass=".24" diaginertia=".0002 .0002 .0002"/>
      <geom type="box" pos="0 0 .045" size=".031 .012 .010" rgba=".11 .21 .31 1"/>
      <geom type="box" pos="0 -.012 .045" size=".022 .0005 .004" material="teal"/>
      <geom type="cylinder" pos="0 0 .060" size=".012 .006" material="metal"/>
      <geom type="cylinder" pos="0 0 .115" size=".008 .052" material="metal"/>
      <geom type="cylinder" pos="0 0 .181" size=".012 .035" rgba=".15 .25 .35 1"/>
      <geom type="cylinder" pos="0 0 .151" size=".0122 .002" material="teal"/>
    """
    for side, s in [("L", -1), ("R", 1)]:
        xml += f"""
        <body name="{side}" gravcomp="1">
        <joint type="slide" name="{side}" axis="{s} 0 0"/>
        <inertial pos="0 0 .016" mass=".018" diaginertia=".00001 .00001 .00001"/>
        <geom type="box" class="hit" size=".00085 .0048 .014" pos="{s * 0.0014} 0 .0173" material="metal"/>
        <geom type="box" size=".005 .009 .004" pos="0 0 .033" material="metal"/>
        <body name="wheel{side}" gravcomp="1">
          <joint type="hinge" name="roll{side}" axis="1 0 0" armature=".00002"/>
          <inertial pos="0 0 0" mass=".003" diaginertia=".00000005 .00000004 .00000005"/>
          <geom name="pad{side}" class="hit" type="box" size=".0015 .0033 .0033" condim="4" friction="1.6 .004 .0001" material="teal"/>
        </body></body>"""
    xml += "</body>"
    for piece in plan["pieces"]:
        name = piece["id"]
        pos, quat = initial_pose(piece)
        init = " ".join(map(str, pos))
        q = " ".join(map(str, quat))
        free = f'<freejoint name="j{name}"/>' if piece["dynamic"] else ""
        xml += f"""<body name="{name}" pos="{init}" quat="{q}">
        {free}
        <!--faces_{name}-->
        <inertial pos="0 0 0" mass=".006" diaginertia=".00000042 .00000035 .00000072"/>
        <geom class="hit" type="box" name="base{name}" size=".0125 .012 .004" pos="0 -.002 0" rgba="0 0 0 0"/>
        <geom type="mesh" mesh="tile" material="honey"/>
        <geom class="hit" type="box" name="point{name}" size=".004 .0019 .00385" pos="0 .0119 0" rgba="0 0 0 0"/>
        </body>"""
    xml += "</worldbody><actuator>"
    for j in ["X", "Y", "Z", "yaw", "L", "R", "rollL", "rollR"]:
        if j in ("X", "Y", "Z"):
            gains = 'kp="12500" kv="112"'
        elif j in ("L", "R"):
            gains = 'kp="900" kv="8" forcerange="-2 2"'
        elif j == "yaw":
            gains = 'kp="15" kv=".21"'
        else:
            gains = 'kp=".25" kv=".0045"'
        xml += f'<position joint="{j}" {gains}/>'
    return xml + "</actuator></mujoco>"


def initial_pose(piece, offset=(0.0, 0.0, 0.0)):
    x, y = piece["xy"]
    dx, dy, angle = offset
    yaw = math.pi * piece["color"] + math.radians(angle)
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    # Z 軸で先後、ローカル Y 軸で成りを表現。先端はローカル +Y。
    quat = [0, -s, c, 0] if piece["promoted"] else [c, 0, 0, s]
    return [x + dx * 0.001, y + dy * 0.001, 0.00406 if piece["dynamic"] else 0.004], quat


def pose(d, name):
    body = d.body(name)
    R = body.xmat.reshape(3, 3)
    return body.xpos.copy(), math.atan2(-R[0, 1], R[1, 1]), float(R[2, 2])


def new_state(m, plan, offsets):
    d = mj.MjData(m)
    d.ctrl[:] = START
    d.qpos[:8] = d.ctrl[[0, 1, 2, 3, 4, 6, 5, 7]]
    for p in plan["pieces"]:
        if p["dynamic"]:
            pos, q = initial_pose(p, offsets.get(p["id"], (0.0, 0.0, 0.0)))
            d.joint("j" + p["id"]).qpos[:] = pos + q
    mj.mj_forward(m, d)
    return d


def scenario(plan, seed, jitter=4.0, tilt=3.0):
    # 最初に動かす順に乱数を割当てる。再利用する駒への初期ずれは 1 回のみ。
    ids = list(dict.fromkeys(op["piece"] for op in plan["ops"]))
    limits = np.array([jitter, jitter, tilt], float)
    return dict(zip(ids, np.random.default_rng(seed).uniform(-limits, limits, (len(ids), 3))))


def observe(d, name, src, mode, model):
    pos, a, _ = pose(d, name)
    delta = (pos[:2] - src) * 1000
    if mode == "fixed":
        return delta, np.zeros(2)
    from vision import estimate, project

    mask = project(*delta, a)
    if mode == "bounds":
        rows, cols = np.where(mask)
        if rows.size == 0:
            raise ValueError("駒の輪郭が対象範囲にない")
        est = np.array(
            [(cols.max() + cols.min()) / 2 - 31.5, 31.5 - (rows.max() + rows.min()) / 2]
        ) * (40 / 64)
    elif mode == "ridge":
        est = np.array(estimate(model, mask))
    else:
        raise ValueError("不明な制御方式")
    return delta, est


def run(m, plan, offsets, mode, model, record=False, sensor=None):
    d = new_state(m, plan, offsets)
    rows = []
    stream = []
    stage = 0
    index = -1
    step = 0

    pads = [m.geom("pad"+side).id for side in ("L", "R")]

    def contacts():
        if index < 0:
            return [False, False]
        target = m.body(plan["ops"][index]["piece"]).id
        touched = set()
        for a, b in d.contact.geom:
            if m.geom_bodyid[a] == target:
                touched.add(b)
            if m.geom_bodyid[b] == target:
                touched.add(a)
        return [pad in touched for pad in pads]

    def segment(phase, secs, **targets):
        nonlocal step
        a = d.ctrl.copy()
        b = a.copy()
        for name, val in targets.items():
            if name == "grip":
                b[4:6] = val
            elif name == "roll":
                b[6:8] = val
            else:
                b[{"x": 0, "y": 1, "z": 2, "yaw": 3}[name]] = val
        n = round(secs / DT)
        t = np.arange(1, n + 1) / n
        u = (t**3 * (10 + t * (-15 + 6 * t)))[:, None]
        cmds = a + (b - a) * u
        if not record and np.array_equal(a, b):
            mj.mj_step(m, d, nstep=n)
            step += n
        else:
            for ctrl in cmds:
                d.ctrl[:] = ctrl
                mj.mj_step(m, d)
                step += 1
                if record and step % 10 == 0:
                    stream.append((stage, phase, index, d.qpos.copy(), abs(d.actuator_force[4:6]), contacts()))
        if not np.isfinite(d.qpos).all() or abs(d.time - step * DT) > DT * 0.1:
            raise RuntimeError("物理計算で発散またはリセットが発生した")

    segment("ready", 0.45)
    for index, op in enumerate(plan["ops"]):
        stage = op["ply"]
        name = op["piece"]
        src, dst = op["src"], op["dst"]
        before = {p["id"]: pose(d, p["id"])[0] for p in plan["pieces"]}
        up = math.inf
        for attempt in (1, 2):
            target = np.array(dst)
            if sensor:
                src = op["src"] if attempt == 1 else dst
                delta = (pose(d, name)[0][:2] - src) * 1000
                try:
                    est = sensor.read(d, index, attempt, "before", src, mode, model)
                finally:
                    if sensor.events:
                        sensor.score(delta)
                if mode == "fixed":
                    est = np.zeros(2)
                if index == 0 and (attempt == 1 or sensor.persistent):
                    target += sensor.bias / 1000
            else:
                delta, est = observe(d, name, src, mode, model)
            if attempt == 1:
                initial, command = delta, est
            x, y = np.array(src) + est / 1000
            # 直前の姿勢から近い方へ回す。回転を戻すときは把持を解除してから行う。
            duration = 0.47 + 0.96 * math.hypot(x - d.ctrl[0], y - d.ctrl[1])
            segment("approach", duration, x=x, y=y, z=LIFT, yaw=0.0, roll=0.0)
            segment("lower", 0.34, z=LOW)
            segment("grip", 0.19, grip=CLOSE)
            segment("grip", 0.08)
            segment("lift", 0.40, z=LIFT)
            if attempt == 1 and (op["yaw"] or op["flip"]):
                segment(
                    "rotate",
                    0.83,
                    yaw=math.pi if op["yaw"] else 0.0,
                    roll=math.pi if op["flip"] else 0.0,
                )
                segment("rotate", 0.06)
            segment("carry", 0.55 + 0.88 * math.dist(src, dst), x=target[0], y=target[1])
            up = min(up, pose(d, name)[0][2] - 0.004)
            segment("place", 0.40, z=LOW)
            segment("place", 0.06)
            segment("release", 0.16, grip=OPEN)
            segment("withdraw", 0.37, z=LIFT)
            if sensor:
                segment("verify", 0.85, x=START[0], y=START[1])
            segment("verify", 0.28)
            if not sensor:
                break
            try:
                seen = sensor.read(d, index, attempt, "after", dst, mode, model)
            finally:
                sensor.score((pose(d, name)[0][:2] - dst) * 1000)
            if not sensor.repair or np.linalg.norm(seen) <= 2:
                break
        delta, est = initial, command
        end, theta, normal = pose(d, name)
        error = np.linalg.norm(end[:2] - dst) * 1000
        angle = abs(math.degrees(math.remainder(theta - math.pi * op["color"], 2 * math.pi)))
        drift = max(
            (
                np.linalg.norm(pose(d, v)[0][:2] - p[:2]) * 1000
                for v, p in before.items()
                if v != name
            ),
            default=0.0,
        )
        face_ok = normal * (-1 if op["promoted"] else 1) > math.cos(math.radians(5))
        ok = (
            up > 0.030
            and error <= 2.0
            and abs(end[2] - 0.004) < 0.0005
            and angle < 5
            and drift < 1.0
            and face_ok
        )
        rows.append(
            dict(
                op=index,
                ply=stage,
                usi=op["usi"],
                action=op["action"],
                piece=name,
                flip=int(op["flip"]),
                yaw=int(op["yaw"]),
                dx_mm=delta[0],
                dy_mm=delta[1],
                estimate_x=est[0],
                estimate_y=est[1],
                carry_mm=up * 1000,
                error_mm=error,
                yaw_deg=angle,
                face_ok=int(face_ok),
                other_mm=drift,
                success=int(ok),
            )
        )
    segment("home", 0.92, x=START[0], y=START[1], z=START[2], yaw=0.0, roll=0.0)
    segment("done", 1.10)
    return rows, stream


def save_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_run(out, plan, rows, stream):
    out.mkdir(exist_ok=True, parents=True)
    save_csv(out / "moves.csv", rows)
    (out / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    stages, phases, ops, states, forces, contact = zip(*stream)
    np.savez_compressed(
        out / "run.npz",
        stage=stages,
        phase=phases,
        op=ops,
        qpos=states,
        force=forces,
        contact=contact,
        dt=DT * 10,
        usi=plan["line"],
        sfen=plan["sfen"],
    )


MODES = ("fixed", "bounds", "ridge")
SEED = 20261220


def summarize(rows, n_ops):
    summary = []
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        e = np.array([float(r["error_mm"]) for r in group])
        ok = np.array([int(r["success"]) for r in group], dtype=bool)
        summary.append(
            dict(
                mode=mode,
                trials=len(e) // n_ops,
                solved=int(ok.reshape(-1, n_ops).all(axis=1).sum()),
                placed=int(ok.sum()),
                moves=len(e),
                mean_mm=e.mean(),
                p95_mm=np.percentile(e, 95),
                max_mm=e.max(),
                other_max_mm=max(float(r["other_mm"]) for r in group),
            )
        )
    return summary


def benchmark(out, m, plan, learner):
    bench = []
    for i in range(plan["trials"]):
        seed = plan["seed"] + i
        offsets = scenario(plan, seed, plan["jitter_mm"], plan["tilt_deg"])
        for mode in MODES:
            if plan.get("camera"):
                import camera
                sensor = camera.Sensor(m, out / "trials" / f"{seed}-{mode}", repair=False)
                try:
                    result, _ = run(m, plan, offsets, mode, learner, sensor=sensor)
                finally:
                    sensor.renderer.close()
            else:
                result, _ = run(m, plan, offsets, mode, learner)
            bench.extend(dict(mode=mode, trial=i + 1, seed=seed, **r) for r in result)
        if (i + 1) % 5 == 0:
            print(f"比較実験 {i + 1}/{plan['trials']}", flush=True)
    save_csv(out / "benchmark.csv", bench)
    save_csv(out / "summary.csv", summarize(bench, len(plan["ops"])))


def examples():
    return json.loads((BASE / "examples.json").read_text(encoding="utf8"))


def build(sfen, pins=(None, None, None), *, seed=SEED, jitter=4.0, tilt=3.0, trials=0, tsume=False):
    result = solve.analyze(sfen, tsume=tsume)
    line = solve.select_line(result, *pins)
    plan = make_plan(result["sfen"], line, tsume=tsume)
    plan.update(seed=seed, jitter_mm=jitter, tilt_deg=tilt, trials=trials, mode="ridge")
    return plan, dict(result, selected=line)


def execute(out, plan, result, learner):
    # 既存の結果と新しい動画の混在を防ぐ。呼出し元が退避を担当する。
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} に既存のファイルがある。空の出力先か run_wsl.sh を使うこと")
    offsets = scenario(plan, plan["seed"], plan["jitter_mm"], plan["tilt_deg"])
    if plan.get("camera"):
        import camera
        m = mj.MjModel.from_xml_string(camera.scene(model_xml(plan)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
        sensor = camera.Sensor(m, out, bias=plan.get("bias_mm", (0, 0)))
        try:
            rows, stream = run(m, plan, offsets, plan["mode"], learner, True, sensor)
        finally:
            sensor.renderer.close()
    else:
        m = mj.MjModel.from_xml_string(model_xml(plan))
        rows, stream = run(m, plan, offsets, plan["mode"], learner, record=True)
    save_run(out, plan, rows, stream)
    (out / "analysis.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    if plan["trials"]:
        benchmark(out, m, plan, learner)
    return rows


def main():
    p = argparse.ArgumentParser(description="SFEN から 3 手詰めを解き、両者の手を MuJoCo で指す")
    p.add_argument("--camera", action="store_true", help="RGB観測と1回の再把持")
    p.add_argument("--bias-mm", type=float, default=0., help="最初の操作のX方向へ試験用ずれを加える")
    rules = p.add_mutually_exclusive_group()
    rules.add_argument("--tsume-extended", dest="tsume", action="store_const", const="extended", default=False, help="移動合・成り取りも含めて無駄合を検査")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--sfen", help="空白を含めて引用符で囲む")
    src.add_argument("--sfen-file", type=Path, help="UTF-8 の SFEN 1 局")
    src.add_argument("--example", help="収録した例題の名前")
    src.add_argument("--king-2a", action="store_true", help="--example king-2a と同じ")
    src.add_argument("--list-examples", action="store_true", help="例題一覧だけを表示")
    rules.add_argument(
        "--tsume",
        action="store_true",
        help="終局で同じ駒に直ちに取られるだけの持駒の合いを判定する",
    )
    p.add_argument("--fill-hands", action="store_true", help="残りの駒を玉方の持駒に加える")
    for option, text in [("first", "初手"), ("reply", "応手"), ("final", "詰め手")]:
        p.add_argument("--" + option, help=text + "を USI で指定する")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--jitter-mm", type=float, default=4.0, help="初期ずれの絶対値の上限 0〜4 mm")
    p.add_argument("--tilt-deg", type=float, default=3.0, help="初期角度ずれの絶対値の上限 0〜3 度")
    p.add_argument("--trials", type=int, default=0, help="各方式の比較試行数")
    p.add_argument("--out", type=Path, default=OUT, help="空の出力先")
    args = p.parse_args()
    if args.list_examples:
        for key, item in examples().items():
            print(f"{key:20} {item['title']}")
        return
    if (
        args.trials < 0
        or args.seed < 0
        or not 0 <= args.jitter_mm <= 4
        or not 0 <= args.tilt_deg <= 3
    ):
        p.error("試行数、乱数種、初期ずれ、角度の指定範囲を確認すること")
    pins = (args.first, args.reply, args.final)
    try:
        sfen = solve.SFEN if args.sfen is None else args.sfen
        if args.sfen_file:
            sfen = args.sfen_file.read_text(encoding="utf-8-sig").strip()
        if args.king_2a or args.example is not None:
            key = "king-2a" if args.king_2a else args.example
            item = examples().get(key)
            if not item:
                p.error("例題名を --list-examples で確認すること")
            sfen = item["sfen"]
            if pins == (None, None, None):
                pins = item["line"]  # 探索してから該当の変化を選ぶ
        if args.fill_hands:
            sfen = solve.fill_hands(sfen)
        plan, result = build(
            sfen,
            pins,
            seed=args.seed,
            jitter=args.jitter_mm,
            tilt=args.tilt_deg,
            trials=args.trials,
            tsume=args.tsume,
        )
        if args.bias_mm and (not args.camera or not math.isfinite(args.bias_mm)):
            raise ValueError("--bias-mm には --camera と有限の値が必要")
        if args.camera:
            plan.update(camera=True, sensor_version=1, bias_mm=[args.bias_mm, 0.])
        print("SFEN", plan["sfen"])
        print(
            "正解初手数",
            len(result["three_ply"]),
            "選択初手への応手数",
            len(result["three_ply"][plan["line"][0]]),
        )
        print("選択手順", *plan["line"], " 把持回数", len(plan["ops"]), flush=True)
        if plan.get("omitted_drops"):
            print("終局では指定規則で無駄合と判定した合いを省略する。")
        import vision

        rows = execute(args.out, plan, result, vision.train())
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    for r in rows:
        print(
            f"{r['ply']} 手目 {r['usi']:6} {r['piece']:4} {r['action']:8} "
            f"誤差 {r['error_mm']:.3f} mm  {'OK' if r['success'] else 'NG'}"
        )
    if not all(r["success"] for r in rows):
        raise SystemExit("物理操作に失敗。moves.csv と run.npz を保存した。")


if __name__ == "__main__":
    main()
