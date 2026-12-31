"""例題、別解、派生局面の手順を実際に指して検証し、結果を CSV にまとめる。"""

import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
import robot
import verify
import vision


@lru_cache(maxsize=1)
def trained_model():
    return vision.train()


def tasks(args):
    for key, item in robot.examples().items():
        sfen = item["sfen"]
        tree = robot.solve.analyze(sfen)["three_ply"]
        lines = [item["line"]]
        if args.all_lines:
            lines += [
                [a, b, c]
                for a, d in tree.items()
                for b, v in d.items()
                for c in v
                if [a, b, c] != item["line"]
            ]
        for n, line in enumerate(lines):
            case = key if n == 0 else f"{key}_{n + 1}"
            yield case, sfen, line, args.seed, args.keep, args.camera
    if args.generated:
        from test_plan import SEEDS, expected_lines, variants

        for key in SEEDS:
            sfen = robot.examples()[key]["sfen"]
            for i, (sf, tr) in enumerate(variants(sfen), 1):
                for j, line in enumerate(sorted(expected_lines(key)), 1):
                    yield (
                        f"generated_{key}_{i}_{j}",
                        sf,
                        [m.translate(tr) for m in line],
                        args.seed,
                        args.keep, args.camera,
                    )


def assess(task):
    case, sfen, line, seed, keep, rgb = task
    report = dict(
        example=case,
        sfen=sfen,
        usi=" ".join(line),
        seed=seed,
        operations=0,
        captures=0,
        flips=0,
        max_error_mm="",
        max_yaw_deg="",
        max_other_mm="",
        success=0,
        reason="",
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = keep / case if keep else Path(tmp)
            plan, result = robot.build(sfen, line, seed=seed)
            if rgb:
                plan.update(camera=True, sensor_version=1)
            rows = robot.execute(out, plan, result, trained_model())
            report.update(
                operations=len(rows),
                captures=sum(r["action"] == "capture" for r in rows),
                flips=sum(r["flip"] for r in rows),
                max_error_mm=max(r["error_mm"] for r in rows),
                max_yaw_deg=max(r["yaw_deg"] for r in rows),
                max_other_mm=max(r["other_mm"] for r in rows),
            )
            verify.check(out, quiet=True)
            report["success"] = 1
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__} {exc}"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, help="新規作成する CSV ファイル")
    p.add_argument("--keep", type=Path, help="各局の結果を保存する新規ディレクトリー")
    p.add_argument("--seed", type=int, default=robot.SEED)
    p.add_argument("--all-lines", action="store_true", help="同じ問題の別解と全変化も試験する")
    p.add_argument("--generated", action="store_true", help="派生 156 局の全変化を追加する")
    p.add_argument("--camera", action="store_true", help="RGB観測を使う。EGL で起動すること")
    p.add_argument("--jobs", type=int, default=1, help="並列実行するプロセス数")
    args = p.parse_args()
    if args.jobs < 1 or args.seed < 0:
        p.error("並列数は 1 以上、乱数種は 0 以上とする")
    if args.report and args.report.exists():
        p.error("レポートの保存先には未使用の名前を指定すること")
    if args.keep:
        args.keep.mkdir(exist_ok=False, parents=True)
    cases = []
    work = list(tasks(args))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, report in enumerate(pool.map(assess, work), 1):
            print(
                f"{i}/{len(work)}",
                report["example"],
                "OK" if report["success"] else report["reason"],
                flush=True,
            )
            cases.append(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        robot.save_csv(args.report, cases)
    successes = sum(r["success"] for r in cases)
    print(f"物理実験成功 {successes} / {len(cases)} 手順")
    if successes != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
