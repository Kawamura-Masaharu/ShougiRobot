"""基本形と乱数種を固定して画像制御を比較する。"""
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
import camera
import robot
import vision


def init(root):
    global plan, model, learner, folder
    folder = root
    plan, _ = robot.build(robot.solve.SFEN)
    model = mj.MjModel.from_xml_string(camera.scene(robot.model_xml(plan)))
    learner = vision.train()


def trial(job):
    mode, i, mm, repeat = job
    seed = robot.SEED + i
    bias = mm * np.array([np.cos(i*np.pi/5), np.sin(i*np.pi/5)])
    dest = folder / f'{mode}-{seed}-{mm}-{int(repeat)}'
    sensor = camera.Sensor(model, dest, bias, bool(mm), repeat)
    info = dict(mode=mode, seed=seed, mm=mm, persistent=int(repeat), bx=bias[0], by=bias[1])
    try:
        work = dict(plan, ops=plan['ops'][:1]) if mm else plan
        rows, _ = robot.run(model, work, robot.scenario(plan, seed), mode, learner, sensor=sensor)
        return [dict(**info, **r, **details(sensor.events, r['op'])) for r in rows]
    except ValueError as e:
        return [dict(**info, op=sensor.events[-1]['op'], success=0,
                     **details(sensor.events, sensor.events[-1]['op'], str(e)))]
    finally:
        sensor.renderer.close()


def details(events, op, reason=''):
    after = [e for e in events if e['op']==op and e['phase']=='after']
    return dict(first_mm=after[0]['true_mm'] if after else '',
                seen_mm=after[0].get('seen_mm','') if after else '',
                retry=events[-1]['attempt']-1, reason=reason)


def summary(rows):
    for mode in robot.MODES:
        subset = [r for r in rows if r['mode']==mode and not r['mm']]
        yield stats(mode, subset, 3)
    for mm in (1,3,5):
        subset = [r for r in rows if r['mm']==mm and not r['persistent']]
        yield stats(str(mm)+'mm', subset, 1)


def stats(label, rows, count):
    seeds = set(r['seed'] for r in rows)
    solved = sum(sum(r['success'] for r in rows if r['seed']==s)==count for s in seeds)
    err = [r['error_mm'] for r in rows if 'error_mm' in r]
    return dict(condition=label, solved=solved, trials=len(seeds), operations=len(err),
                passed=sum(r['success'] for r in rows), mean=np.mean(err), p95=np.percentile(err,95),
                max_other=max(r['other_mm'] for r in rows if 'other_mm' in r),
                retries=sum(r['retry'] for r in rows), stops=sum(bool(r['reason']) for r in rows))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    root.mkdir(parents=True)
    jobs = [(m,i,0,False) for i in range(30) for m in robot.MODES]
    jobs += [('ridge',i,mm,False) for i in range(10) for mm in (1,3,5)]
    jobs += [('ridge',0,14,False), ('ridge',0,5,True)]
    with get_context('spawn').Pool(6, initializer=init, initargs=(root,)) as pool:
        rows = [r for result in pool.map(trial,jobs) for r in result]
    robot.save_csv(root/'study.csv', rows)
    robot.save_csv(root/'summary.csv', list(summary(rows)))
