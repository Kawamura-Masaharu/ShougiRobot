"""三手詰めの全解から作った動作計画を再生する。実行は python3 -m unittest -v test_plan 。"""

import json
import unittest
from collections import Counter
from itertools import product
from pathlib import Path

import shogi

from plan import make_plan
from solve import analyze, select_line

EXAMPLES = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
SEEDS = (
    "default",
    "king-2a",
    "branches",
    "capture",
    "promote",
    "capture-promote",
    "forced-promotion",
    "redrop",
    "redrop-promoted",
    "rook",
    "interpose",
    "double-capture",
    "promoted-rook",
)


def variants(sfen):
    """攻方玉を追加。左右反転、上下反転（先後と手番も交換）を独立に組み合わせる。"""
    source = shogi.Board(sfen)
    for king, mirror, swap in product(("9i", "7h", "5g"), (False, True), (False, True)):
        transform = {}
        if mirror:
            transform.update(str.maketrans("123456789", "987654321"))
        if swap:
            transform.update(str.maketrans("abcdefghi", "ihgfedcba"))
        board = shogi.Board()
        board.clear()
        board.turn = source.turn ^ swap
        for color, hand in enumerate(source.pieces_in_hand):
            for kind, count in hand.items():
                board.add_piece_into_hand(kind, color ^ swap, count)
        for sq, name in enumerate(shogi.SQUARE_NAMES):
            pc = source.piece_at(sq)
            if name == king:
                if pc is not None:
                    raise ValueError("玉の追加先が空いていない")
                pc = shogi.Piece(shogi.KING, source.turn)
            if pc:
                dest = shogi.SQUARE_NAMES.index(name.translate(transform))
                board.set_piece_at(dest, shogi.Piece(pc.piece_type, pc.color ^ swap))
        yield board.sfen(), transform


def lines(result):
    return {
        (a, b, c)
        for a, replies in result["three_ply"].items()
        for b, finals in replies.items()
        for c in finals
    }


# 例題の実演手順以外にもある正解。探索結果の欠落も検出できるよう固定する。
EXTRA = {
    "branches": {("R*2b", "2a3a", "2b3b+"), ("R*2b", "2a1a", "N*2c")},
    "interpose": {
        ("R*3a", "1a1b", "3b2c+"),
        ("R*3a", "1a1b", "3c2c"),
        ("R*2a", "1a1b", "2a2b+"),
        ("R*2a", "1a1b", "3c2c"),
        *(("R*3a", p + "*2a", "3a2a+") for p in "LNSGBR"),
    },
    "double-capture": {("G*2b", "2a2b", "2c2b+")},
    "promoted-rook": {("S*2b", "1a1b", "N*2d")},
}


def expected_lines(key):
    return {tuple(EXAMPLES[key]["line"])} | EXTRA.get(key, set())


# plan の座標変換は呼ばず、盤と駒台の寸法から逆引き表を作る。単位は m。
LOCATIONS = {
    ((i % 9 - 4) * 40 / 1000, (4 - i // 9) * 40 / 1000): name
    for i, name in enumerate(shogi.SQUARE_NAMES)
}
for side, sign in enumerate((1, -1)):
    for slot in range(45):
        x = sign * (226 + 40 * (slot // 9))
        y = sign * (160 - 40 * (slot % 9))
        LOCATIONS[x / 1000, y / 1000] = f"hand{side}:{slot}"


class TestPlan(unittest.TestCase):
    def assert_position(self, board, pieces, ids):
        """SFEN にない実体 ID は重複・紛失を検査し、盤面と駒台を別々に照合する。"""
        self.assertCountEqual((p[0] for p in pieces.values()), ids)
        squares, hands = {}, Counter()
        for place, (_, kind, owner, promoted) in pieces.items():
            if place.startswith("hand"):
                self.assertTrue(place.startswith(f"hand{owner}:"))
                self.assertFalse(promoted)
                hands[owner, kind] += 1
            else:
                squares[place] = (kind, owner, promoted)
        expected = {}
        for sq, name in enumerate(shogi.SQUARE_NAMES):
            pc = board.piece_at(sq)
            if pc:
                expected[name] = (pc.symbol()[-1].upper(), pc.color, pc.is_promoted())
        self.assertEqual(squares, expected)
        expected_hand = Counter()
        for owner, hand in enumerate(board.pieces_in_hand):
            for kind, count in hand.items():
                expected_hand[owner, shogi.PIECE_SYMBOLS[kind].upper()] = count
        self.assertEqual(hands, expected_hand)

    def assert_plan(self, sfen, line):
        """駒の移動を実体 ID と座標で再生。反転と旋回の結果から表裏・先後を復元する。"""
        plan = make_plan(sfen, list(line))
        self.assertEqual(plan["sfen"], sfen)
        self.assertEqual(plan["line"], list(line))
        board = shogi.Board(sfen)
        states = [board.sfen()]
        pieces, ids = {}, set()
        active = {op["piece"] for op in plan["ops"]}
        for p in plan["pieces"]:
            place = LOCATIONS[tuple(p["xy"])]
            self.assertEqual(p["location"], place)
            self.assertNotIn(place, pieces)
            self.assertNotIn(p["id"], ids)
            ids.add(p["id"])
            if p["id"] in active:
                self.assertTrue(p["dynamic"])
            pieces[place] = (p["id"], p["kind"], p["color"], p["promoted"])
        self.assert_position(board, pieces, ids)

        operations = iter(plan["ops"])
        taken = {}
        for ply, usi in enumerate(line, 1):
            move = shogi.Move.from_usi(usi)
            self.assertIn(move, board.legal_moves)
            target = shogi.SQUARE_NAMES[move.to_square]
            actions = ["capture"] if board.piece_at(move.to_square) else []
            actions.append("drop" if move.drop_piece_type else "move")
            for action in actions:
                op = next(operations, None)
                self.assertIsNotNone(op)
                self.assertEqual((op["ply"], op["usi"], op["action"]), (ply, usi, action))
                src = LOCATIONS[tuple(op["src"])]
                dst = LOCATIONS[tuple(op["dst"])]
                self.assertNotIn(dst, pieces)
                piece_id, kind, owner, promoted = pieces.pop(src)
                self.assertEqual(op["piece"], piece_id)
                self.assertEqual((op["color_before"], op["was_promoted"]), (owner, promoted))
                if action == "capture":
                    self.assertEqual(src, target)
                    self.assertTrue(dst.startswith(f"hand{board.turn}:"))
                    taken[board.turn, kind] = piece_id
                else:
                    self.assertEqual(dst, target)
                    if action == "move":
                        self.assertEqual(src, shogi.SQUARE_NAMES[move.from_square])
                    else:
                        self.assertTrue(src.startswith(f"hand{board.turn}:"))
                        self.assertEqual(kind, shogi.PIECE_SYMBOLS[move.drop_piece_type].upper())
                        if (board.turn, kind) in taken:
                            self.assertEqual(piece_id, taken.pop((board.turn, kind)))
                # 横軸の半回転は表裏と向きの両方、鉛直軸の半回転は向きだけを変える。
                owner ^= op["flip"] ^ op["yaw"]
                promoted ^= op["flip"]
                self.assertEqual((op["color"], op["promoted"]), (owner, promoted))
                pieces[dst] = (piece_id, kind, owner, promoted)
            board.push(move)
            if ply != 2:
                self.assertTrue(board.is_check())
            states.append(board.sfen())
            self.assert_position(board, pieces, ids)
        self.assertIsNone(next(operations, None))
        self.assertEqual(plan["states"], states)
        self.assertTrue(board.is_checkmate())

    def assert_all_branches(self, sfen, expected):
        result = analyze(sfen)
        self.assertEqual(result["mate_in_one"], [])
        self.assertEqual(lines(result), expected)
        for first, replies in result["three_ply"].items():
            board = shogi.Board(sfen)
            board.push_usi(first)
            self.assertEqual(set(replies), {m.usi() for m in board.legal_moves})
        for line in sorted(expected):
            with self.subTest(line=line):
                self.assertEqual(select_line(result, *line), list(line))
                self.assert_plan(sfen, line)

    def test_examples(self):
        self.assertEqual(len({e["sfen"] for e in EXAMPLES.values()}), len(EXAMPLES))
        for key, example in EXAMPLES.items():
            with self.subTest(example=key):
                self.assert_all_branches(example["sfen"], expected_lines(key))

    def test_generated(self):
        # 13 初形 × 玉の位置 3 通り × 左右 2 通り × 上下・先後 2 通り。
        seen = {e["sfen"] for e in EXAMPLES.values()}
        for key in SEEDS:
            for sfen, transform in variants(EXAMPLES[key]["sfen"]):
                with self.subTest(seed=key, sfen=sfen):
                    self.assertNotIn(sfen, seen)
                    seen.add(sfen)
                    expected = {
                        tuple(m.translate(transform) for m in line) for line in expected_lines(key)
                    }
                    self.assert_all_branches(sfen, expected)
        self.assertEqual(len(seen) - len(EXAMPLES), 156)


if __name__ == "__main__":
    unittest.main()
