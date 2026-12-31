"""同梱の物理ログと方式別の比較表を検算する。"""
from pathlib import Path
import csv
import json
import numpy as np
import robot
import verify
import study

ROOT = Path("results_v3")


def rows(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def compare(saved, actual):
    assert len(saved) == len(actual)
    for a,b in zip(saved, actual):
        for k,v in b.items():
            assert (a[k]==v if isinstance(v,str) else np.isclose(float(a[k]), v)), (k,a[k],v)


def main():
    for name in ("unseen","white","retry","moving-block","extended"):
        verify.check(ROOT/name)
    a,b = [json.loads((ROOT/f"tree{i}.json").read_text()) for i in (0,12)]
    assert a.pop("selected") != b.pop("selected") and a == b
    assert len(a["three_ply"]["4c1c+"]) == 8
    baseline, rgb = rows("physics.csv"),rows("rgb.csv")
    assert len(rgb)==len(baseline)==356 and len({r['sfen'] for r in rgb})==174
    for x,y in zip(baseline,rgb):
        assert x['success']==y['success']=='1'
        for key in ('sfen','usi','seed','operations','captures','flips'):
            assert x[key]==y[key]
    for group in (baseline,rgb):
        print('手順数、操作数、駒取り、反転、最大誤差 mm',len(group),
              *(sum(int(r[k]) for r in group) for k in ('operations','captures','flips')),
              max(float(r['max_error_mm']) for r in group))
    compare(rows("mask.csv"), robot.summarize(rows("mask_trials.csv"),3))
    records=rows("study/study.csv")
    for r in records:
        for k in ("success","mm","retry","op","seed","persistent"):
            r[k]=int(r[k])
        if not r["reason"]:
            for k in ("error_mm","other_mm"):
                r[k]=float(r[k])
    assert len(records)==302
    stops=[r for r in records if r['reason']]
    assert [(r['mm'],r['retry'],r['success']) for r in stops]==[(14,0,0),(5,1,0)]
    for r in stops:
        folder=ROOT/'study'/f"ridge-{r['seed']}-{r['mm']}-{r['persistent']}"
        event=json.loads((folder/'observations.json').read_text())[-1]
        assert event['stop']==r['reason'] and (folder/event['image']).is_file()
    compare(rows("study/summary.csv"),list(study.summary(records)))
    for mode in robot.MODES:
        actual=[(r['seed'],r['op']) for r in records if r['mode']==mode and not r['mm']]
        assert actual==[(seed,i) for seed in range(robot.SEED,robot.SEED+30) for i in range(3)]
    print('探索木、比較集計と停止記録を確認')


if __name__=="__main__":
    main()
