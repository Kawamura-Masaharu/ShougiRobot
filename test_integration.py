"""通常試験と、EGL/OSMesa を使うカメラ統合試験。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
import shogi
import solve


class Rules(unittest.TestCase):
    def test_extended(self):
        for sfen, expected in (
            ("7lk/7r1/8R/7N1/9/9/9/9/9 w - 1", True),
            ("7sk/7p1/8R/7N1/9/9/9/9/9 w - 1", True),
            ("7lk/7r1/8R/7N1/9/9/9/9/9 w p 1", False),
            ("8k/7p1/8R/7N1/9/9/9/9/9 w p 1", False),
        ):
            board = shogi.Board(sfen)
            self.assertFalse(solve.is_mate(board, True))
            self.assertEqual(solve.is_mate(board, "extended"), expected)
            self.assertEqual(board.sfen(), sfen)
        # ２一銀の移動合を飛車で取る場合、成らないと２一に逃げる。
        board = shogi.Board("7sk/7p1/8R/7N1/9/9/9/9/9 w - 1")
        board.push_usi("2a1b")
        board.push_usi("1c1b")
        self.assertFalse(solve.is_mate(board))
        board.pop()
        board.push_usi("1c1b+")
        self.assertTrue(solve.is_mate(board))

    def test_extended_line(self):
        sfen = "7s1/7pk/4R4/9/9/9/9/9/9 b N"
        self.assertFalse(solve.analyze(sfen, True)["three_ply"])
        self.assertEqual(solve.analyze(sfen, "extended")["three_ply"],
                         {"N*2d": {"1b1a": ["5c1c", "5c1c+"]}})

    def test_unlisted(self):
        sfen = solve.fill_hands(Path(__file__).with_name("unseen.sfen").read_text())
        self.assertEqual(solve.solve(sfen), ["3e2c", "1a1b", "N*2d"])


@unittest.skipUnless(os.getenv("MUJOCO_GL") in ("egl", "osmesa"), "要 EGL / OSMesa")
class Camera(unittest.TestCase):
    def test_edges(self):
        import robot, vision, camera
        from plan import square, tray
        xy = [square(code) for code in ("1a","9a","1i","9i")]
        xy += [tray(c, s) for c in (0,1) for s in (36,44)]
        plan = dict(pieces=[dict(id=f"p{i}", xy=p, color=i%2, promoted=False,
                                 dynamic=True) for i,p in enumerate(xy)])
        m = robot.mj.MjModel.from_xml_string(camera.scene(robot.model_xml(plan)))
        d = robot.new_state(m, plan, {})
        with robot.mj.Renderer(m,640,1344) as renderer:
            rgb = camera.snapshot(renderer,d)
        learner = vision.train()
        for p in xy:
            self.assertLess(np.linalg.norm(camera.measure(rgb,p,"ridge",learner)), .2)
        with self.assertRaisesRegex(ValueError,"corner"):
            camera.calibrate(np.zeros_like(rgb))

    def test_retry(self):
        import robot, vision, verify
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan, result = robot.build(robot.examples()["redrop-promoted"]["sfen"])
            plan.update(camera=True, sensor_version=1, bias_mm=[5,0])
            robot.execute(out, plan, result, vision.train())
            verify.check(out, True)
            events = json.loads((out/"observations.json").read_text())
            self.assertEqual(len(events), 10)
            self.assertGreater(events[1]["seen_mm"], 2)
            self.assertLess(events[3]["true_mm"], 2)
            events[3]["seen_mm"] = 5
            (out/"observations.json").write_text(json.dumps(events))
            with self.assertRaisesRegex(ValueError,"推定値"):
                verify.check(out, True)
