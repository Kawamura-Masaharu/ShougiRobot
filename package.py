"""配布するコード、実測表、代表ログだけを選択。実行環境と個人の入力は含めない。"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

files = """
.gitignore README.md MODEL.md report_template.html requirements.txt requirements-lock.txt
setup_wsl.sh run_wsl.sh experiment.sh media.sh
clips/PAI応用2_最終課題_OP.mp4 clips/PAI応用2_最終課題_ED.mp4
solve.py plan.py robot.py vision.py camera.py preview.py verify.py check_examples.py
study.py validate.py film.py report.py package.py test_plan.py test_record.py
test_solver.py test_integration.py examples.json unseen.sfen
""".split()
dest = Path("submission")
dest.mkdir(exist_ok=True)
with ZipFile(dest/"ShogiRobot_source.zip","w",ZIP_DEFLATED) as z:
    for path in files:
        z.write(path,"ShogiRobot/"+path)
    z.writestr("ShogiRobot/position.sfen","8k/9/5R3/9/9/9/9/9/9 b Gr2b3g4s4n4l18p 1\n")
    for base in ("results_v3",):
        for path in sorted(Path(base).rglob("*")):
            if not path.is_file() or path.suffix not in (".json",".csv",".npz",".png"):
                continue
            parts = path.parts
            if len(parts)>2 and parts[1] not in {
                'unseen','white','retry','moving-block','extended','study'}:
                continue
            if len(parts)>3 and parts[1]=="study" and parts[2] not in {
                "ridge-20261220-14-0","ridge-20261220-5-1","ridge-20261220-5-0"}:
                continue
            z.write(path,"ShogiRobot/"+path.as_posix())
