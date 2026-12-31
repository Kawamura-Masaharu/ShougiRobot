"""探索器単体の回帰テスト。実行は python3 -m unittest -v test_solver 。"""

import unittest

import shogi

from solve import (
    MIRROR_SFEN,
    SFEN,
    analyze,
    fill_hands,
    is_legal_move,
    is_mate,
    normalize_sfen,
    select_line,
    solve,
)


class TestSolver(unittest.TestCase):
    def assert_line(self, sfen, line):
        """選んだ手順を初形から再生し、初手と終手の王手、終局の詰みを確認する。"""
        board = shogi.Board(normalize_sfen(sfen))
        for i, usi in enumerate(line):
            move = shogi.Move.from_usi(usi)
            self.assertTrue(is_legal_move(board, move), usi)
            board.push(move)
            if i != 1:
                self.assertTrue(board.is_check(), usi)
        self.assertTrue(is_mate(board))

    def test_examples(self):
        for sfen, line in (
            (SFEN, ["S*2b", "1a1b", "N*2d"]),
            (MIRROR_SFEN, ["S*8b", "9a9b", "N*8d"]),
            (SFEN.replace("8k", "7k1"), ["S*2b", "2a1b", "N*2d"]),
            (fill_hands("9/9/9/9/9/9/2g6/9/K8 w sn"), ["S*8h", "9i9h", "N*8f"]),
            ("8k/9/6G2/9/9/9/9/9/8K b SN", ["S*2b", "1a1b", "N*2d"]),
        ):
            with self.subTest(sfen=sfen):
                self.assertEqual(solve(sfen), line)
                self.assert_line(sfen, line)

    def test_normalize_and_fill(self):
        short = "8k/9/6G2/9/9/9/9/9/9 b NS"
        self.assertEqual(normalize_sfen("sfen " + short), short[:-2] + "SN 1")
        self.assertEqual(fill_hands("position sfen " + short + " 0"), SFEN)
        self.assertEqual(fill_hands(SFEN), SFEN)
        self.assertEqual(
            fill_hands("9/9/9/9/9/9/2+p6/9/K8 w sn3P 23"),
            "9/9/9/9/9/9/2+p6/9/K8 w 2R2B4G3S3N4L17Psn 23",
        )

    def test_invalid_sfen(self):
        for sfen in (
            "",
            "8k/9 b - 1",
            "9/9/9/9/9/9/9/9/9 b - 1",
            "7kk/9/9/9/9/9/9/9/9 b - 1",
            "8k/8R/9/9/9/9/9/9/9 b - 1",
            "8k/9/9/9/9/9/9/9/9 b K",
            "8k/9/9/9/9/9/9/9/9 x S",
            "8k/9/9/9/9/9/9/9/9 b - -1",
            "8k/9/9/9/9/9/9/9/9 b 19P",
            "8k/9/9/9/9/9/9/9/9 b S2",
            "8k/9/9/9/9/9/9/9/9 b 0P",
            "8k/9/9/9/9/9/9/9/9 b - 1 moves S*2b",
            "8k/9/8+G/9/9/9/9/9/9 b - 1",
            "8k/9/9/8P/8P/9/9/9/9 b -",
            "8k/N8/9/9/9/9/9/9/9 b -",
            "8k/8/9/9/9/9/9/9/9 b -",
            "8k/9/9/9/9/9/9/9/9 w p",
        ):
            with self.subTest(sfen=sfen), self.assertRaises(ValueError):
                normalize_sfen(sfen)

    def test_all_defenses_and_alternate_finals(self):
        sfen = fill_hands("7k1/9/6G2/9/9/9/9/9/9 b RN")
        result = analyze(sfen)
        self.assertEqual(
            result["three_ply"],
            {
                "R*2b": {"2a3a": ["2b3b+", "3c3b"], "2a1a": ["N*2c"]},
            },
        )
        self.assertEqual(select_line(result), ["R*2b", "2a3a", "3c3b"])
        self.assertEqual(select_line(result, reply="2a1a"), ["R*2b", "2a1a", "N*2c"])
        line = select_line(result, final="2b3b+")
        self.assertEqual(line, ["R*2b", "2a3a", "2b3b+"])
        self.assert_line(sfen, line)
        with self.assertRaises(ValueError):
            select_line(result, reply="2a1a", final="2b3b+")

    def test_forced_promotion_interpositions(self):
        sfen = fill_hands("8k/9/5R3/9/9/9/9/9/9 b G")
        result = analyze(sfen)
        replies = ["1a2a"] + [p + "*1b" for p in "RBGSNLP"]
        self.assertEqual(result["three_ply"], {"4c1c+": {r: ["G*2b"] for r in replies}})
        for reply in replies:
            self.assert_line(sfen, select_line(result, reply=reply))

    def test_defenders_hand_changes_result(self):
        # 玉方の合駒がなければ詰む。一つでも逃れがあれば正解から外す。
        sfen = "8k/9/6G2/9/9/9/9/9/9 b RL 1"
        self.assertIn("L*1c", analyze(sfen)["three_ply"])
        self.assertFalse(analyze(fill_hands(sfen))["three_ply"])

    def test_tsume_only_with_all_hand_blocks_proved(self):
        sfen = fill_hands("7l1/7pk/4R4/9/9/9/9/9/9 b N")
        strict = analyze(sfen)
        self.assertEqual(set(strict), {"sfen", "checks", "mate_in_one", "three_ply"})
        self.assertFalse(strict["three_ply"])
        self.assertEqual(
            analyze(sfen, tsume=True)["three_ply"], {"N*2d": {"1b1a": ["5c1c", "5c1c+"]}}
        )
        line = solve(sfen, tsume=True)
        self.assertEqual(line, ["N*2d", "1b1a", "5c1c"])
        board = shogi.Board(sfen)
        for usi in line:
            board.push_usi(usi)
        self.assertFalse(is_mate(board))
        self.assertTrue(is_mate(board, tsume=True))
        # どの持駒を打っても、１三の飛車でそのまま取れば厳密な詰み。
        for symbol in "RBGSNLP":
            block = shogi.Move.from_usi(symbol + "*1b")
            self.assertTrue(is_legal_move(board, block))
            board.push(block)
            take = shogi.Move.from_usi("1c1b")
            self.assertTrue(is_legal_move(board, take))
            board.push(take)
            self.assertTrue(is_mate(board))
            board.pop()
            board.pop()

    def test_tsume_shortens_first_move(self):
        sfen = "7lk/7l1/4R4/7N1/9/9/9/9/9 b p 1"
        self.assertIn("5c1c", analyze(sfen)["three_ply"])
        shorter = analyze(sfen, tsume=True)
        self.assertEqual(set(shorter["mate_in_one"]), {"5c1c", "5c1c+"})
        self.assertFalse(shorter["three_ply"])
        with self.assertRaisesRegex(ValueError, "1 手詰め"):
            solve(sfen, tsume=True)

    def test_tsume_multiple_blocks(self):
        for sfen in (
            "7lk/7p1/9/7N1/9/9/9/9/8R w r2b4g4s3n3l17p 1",
            "r8/9/9/9/9/1n7/9/1P7/KL7 b R2B4G4S3N3L17P 1",
        ):
            board = shogi.Board(sfen)
            self.assertFalse(is_mate(board))
            self.assertTrue(is_mate(board, tsume=True))
            self.assertEqual(board.sfen(), sfen)

    def test_tsume_cannot_ignore_escape(self):
        for sfen in (
            "8k/7p1/8R/7N1/9/9/9/9/9 w p 1",  # 玉が２一に逃げられる。
            "7lk/7r1/8R/7N1/9/9/9/9/9 w p 1",  # ２二の飛車を１二へ移動合。
            "7lk/7p1/8R/9/9/9/9/9/9 w p 1",  # 持駒を合い、飛車で取ると玉で取れる。
        ):
            with self.subTest(sfen=sfen):
                board = shogi.Board(sfen)
                self.assertTrue(board.is_check())
                self.assertFalse(is_mate(board, tsume=True))
                self.assertEqual(board.sfen(), sfen)

    def test_capture_reuse_and_pinned_pawn_mate(self):
        # ２一銀は飛車にピンされており、１二歩を取れない。打ち歩詰めは禁止。
        sfen = "6Rsk/9/7G1/9/9/9/9/9/9 b P 1"
        result = analyze(sfen)
        self.assertNotIn("P*1b", result["checks"])
        self.assertEqual(set(result["three_ply"]), {"3a2a", "3a2a+"})
        self.assertEqual(select_line(result), ["3a2a", "1a2a", "S*2b"])
        line = select_line(result, first="3a2a+")
        self.assertEqual(line, ["3a2a+", "1a2a", "S*2b"])
        self.assert_line(sfen, line)

    def test_drop_rules(self):
        sfen = "8k/9/9/8P/9/9/9/9/9 b P 1"
        self.assertNotIn("P*1b", analyze(sfen)["checks"])
        self.assertIn("P*1b", analyze(sfen.replace("8P", "8+P"))["checks"])
        board = shogi.Board("8k/9/9/7p1/9/9/9/9/9 b NLP 1")
        for usi in ("N*2b", "P*5a", "L*5a", "N*2d", "P*1a"):
            self.assertFalse(is_legal_move(board, shogi.Move.from_usi(usi)), usi)

    def test_discovered_check_and_own_king(self):
        self.assertIn("3a3b", analyze("5RG1k/9/9/9/9/9/9/9/9 b -")["checks"])
        self.assertFalse(analyze("8k/9/6G2/9/9/9/9/9/r7K b SN")["checks"])

    def test_one_or_no_mate(self):
        one = "8k/9/6G2/7N1/9/9/9/9/9 b S"
        none = "8k/9/9/9/9/9/9/9/9 b S"
        self.assertIn("S*2b", analyze(one)["mate_in_one"])
        self.assertEqual(analyze(none)["three_ply"], {})
        with self.assertRaisesRegex(ValueError, "1 手詰め"):
            solve(one)
        with self.assertRaisesRegex(ValueError, "詰まない"):
            solve(none)


if __name__ == "__main__":
    unittest.main()
