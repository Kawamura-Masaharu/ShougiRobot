"""物理実験から検査までの回帰試験。元の out/ や runs/ は使わない。"""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")
import robot
import verify
import vision
from solve import fill_hands


class TestRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = vision.train()

    def test_redrop_and_corrupt_trajectory(self):
        ex = robot.examples()["redrop-promoted"]
        plan, result = robot.build(ex["sfen"])
        self.assertEqual(plan["line"], ex["line"])
        a, _, _, d = plan["ops"]
        self.assertEqual((a["action"], a["piece"], a["flip"]), ("capture", d["piece"], True))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            robot.execute(out, plan, result, self.model)
            verify.check(out, quiet=True)
            with self.assertRaisesRegex(ValueError, "既存"):
                robot.execute(out, plan, result, self.model)
            with np.load(out / "run.npz", allow_pickle=False) as archive:
                log = dict(archive)
            model = robot.mj.MjModel.from_xml_string(robot.model_xml(plan))
            idx = model.joint("j" + d["piece"]).qposadr[0]
            # 位置の飛びと、向きは合っているが裏面のままの駒の両方を検出する。
            saved = log["qpos"].copy()
            log["qpos"][-1, idx] += 0.1
            np.savez_compressed(out / "run.npz", **log)
            with self.assertRaisesRegex(ValueError, "不連続"):
                verify.check(out, quiet=True)
            log["qpos"] = saved
            saved[-1, idx + 3 : idx + 7] = [0.0, 0.0, 1.0, 0.0]
            np.savez_compressed(out / "run.npz", **log)
            with self.assertRaisesRegex(ValueError, "表裏"):
                verify.check(out, quiet=True)

    def test_tsume_end_to_end(self):
        sfen = fill_hands("7l1/7pk/4R4/9/9/9/9/9/9 b N")
        with self.assertRaisesRegex(ValueError, "詰まない"):
            robot.build(sfen)
        plan, result = robot.build(sfen, tsume=True)
        self.assertTrue(plan["omitted_drops"])
        self.assertEqual(plan["line"], ["N*2d", "1b1a", "5c1c"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            robot.execute(out, plan, result, self.model)
            verify.check(out, quiet=True)
            result["three_ply"].clear()
            (out / "analysis.json").write_text(json.dumps(result), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "探索結果"):
                verify.check(out, quiet=True)


if __name__ == "__main__":
    unittest.main()
