"""SFEN から 3 手詰めを探索する。python-shogi 1.1.1 を使用。

攻方は王手を続け、玉方の合法応手は合駒を含めて全て調べる。
--tsume では、同じ王手駒で取り続けられる持駒の無駄合を終局で省く。
--tsume-extended では移動合と同一駒による成り取りも候補にする。
盤面の手番が攻方。攻方の玉は省略可。持駒は既定で SFEN どおりに扱う。
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import shogi

SFEN = "8k/9/6G2/9/9/9/9/9/9 b SN2r2b3g3s3n4l18p 1"
MIRROR_SFEN = "k8/9/2G6/9/9/9/9/9/9 b SN2r2b3g3s3n4l18p 1"
_STOCK = dict(R=2, B=2, G=4, S=4, N=4, L=4, P=18)
_HAND = re.compile(r"([1-9][0-9]?|)([RBGSNLPrbgsnlp])")


def _parse(sfen):
    if not isinstance(sfen, str):
        raise ValueError("SFEN は文字列で指定する")
    words = sfen.split()
    if words[:2] == ["position", "sfen"]:
        words = words[2:]
    elif words[:1] == ["sfen"]:
        words = words[1:]
    if len(words) == 3:
        words.append("1")
    if len(words) != 4:
        raise ValueError("SFEN は「盤面 b または w 持駒 手数」の形式。手数のみ省略可")
    rows, turn, hands, number = words
    if turn not in ("b", "w") or not re.fullmatch(r"[0-9]{1,10}", number):
        raise ValueError("手番は b または w、手数は 0 以上の整数で指定する")
    if len(rows.split("/")) != 9 or not re.fullmatch(r"[1-9KRBGSNLPkrbgsnlp+/]+", rows):
        raise ValueError("盤面は 9 段の SFEN で指定する")
    if re.search(r"\+(?![RBSNLPrbsnlp])", rows):
        raise ValueError("成駒を表す + は飛角銀桂香歩にだけ付けられる")
    if rows.count("k") > 1 or rows.count("K") > 1:
        raise ValueError("同じ側に玉が 2 枚以上ある")
    if ("k" if turn == "b" else "K") not in rows:
        raise ValueError("玉方の玉が必要")
    stock = Counter(rows.upper())
    if hands != "-":
        if len(hands) > 76 or not re.fullmatch(r"(?:" + _HAND.pattern + r")+", hands):
            raise ValueError("持駒は例「2GS3p」の形式。持駒なしは -")
        for n, p in _HAND.findall(hands):
            stock[p.upper()] += int(n or 1)
    for piece, limit in _STOCK.items():
        if stock[piece] > limit:
            raise ValueError(f"{piece} が規定枚数 {limit} を超えている")
    try:
        board = shogi.Board(" ".join(words))
    except (ValueError, IndexError) as exc:
        raise ValueError("SFEN の盤面を確認すること。各段は 9 升とする") from exc
    pawns = set()
    for square in shogi.SQUARES:
        pc = board.piece_at(square)
        if not pc:
            continue
        if not shogi.can_move_without_promotion(square, pc.piece_type, pc.color):
            raise ValueError("行き所のない生駒がある。成駒なら + を付ける")
        if pc.piece_type == shogi.PAWN:
            file = (pc.color, square % 9)
            if file in pawns:
                raise ValueError("初形で二歩になっている")
            pawns.add(file)
    if board.is_attacked_by(board.turn, board.king_squares[board.turn ^ 1]):
        raise ValueError("初形で玉方が既に王手を受けている")
    return board, stock


def normalize_sfen(sfen):
    """SFEN を検査して正規化。sfen、position sfen 接頭辞も受け付ける。"""
    return _parse(sfen)[0].sfen()


def fill_hands(sfen):
    """盤上にも持駒にも記載のない残りの駒（玉を除く）を玉方に加える。"""
    board, stock = _parse(sfen)
    for symbol, total in _STOCK.items():
        if stock[symbol] < total:
            piece = shogi.Piece.from_symbol(symbol)
            board.add_piece_into_hand(piece.piece_type, board.turn ^ 1, total - stock[symbol])
    return board.sfen()


def _squares(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def _moves(board, sources, targets):
    """盤上の駒の移動。成・不成を区別し、移動後の自玉の安全は別に調べる。"""
    side = board.turn
    allowed = targets & ~board.occupied[side] & ~board.piece_bb[shogi.KING]
    for src in _squares(sources):
        pt = board.piece_type_at(src)
        mask = board.attacks_from(pt, src, board.occupied, side) & allowed
        for dst in _squares(mask):
            if shogi.can_move_without_promotion(dst, pt, side):
                yield shogi.Move(src, dst)
            if shogi.can_promote(src, pt, side) or shogi.can_promote(dst, pt, side):
                yield shogi.Move(src, dst, True)


def _drops(board, targets, *, checks=False):
    side = board.turn
    empty = targets & ~board.occupied.bits
    for pt in range(shogi.PAWN, shogi.KING):
        if not board.has_piece_in_hand(pt, side):
            continue
        mask = empty
        if checks:
            # 駒打ちで王手になるのは、相手玉から逆向きに利く空き升だけ。
            mask &= board.attacks_from(pt, board.king_squares[side ^ 1], board.occupied, side ^ 1)
        for dst in _squares(mask):
            if shogi.can_move_without_promotion(dst, pt, side) and not board.is_double_pawn(
                dst, pt
            ):
                yield shogi.Move(None, dst, drop_piece_type=pt)


def _between(a, b):
    """利きが通る 2 升の間の合駒候補。桂馬による王手では空集合。"""
    dy, dx = b // 9 - a // 9, b % 9 - a % 9
    if dx and dy and abs(dx) != abs(dy):
        return 0
    steps = max(abs(dx), abs(dy))
    if steps <= 1:
        return 0
    step = (b - a) // steps
    return sum(1 << i for i in range(a + step, b, step))


def _evasion_candidates(board):
    side = board.turn
    king = board.king_squares[side]
    yield from _moves(board, 1 << king, shogi.BB_ALL)
    checkers = board.attacker_mask(side ^ 1, king)
    if checkers.bit_count() != 1:
        return  # 両王手は玉の移動でしか解除できない。
    blocks = _between(king, checkers.bit_length() - 1)
    yield from _moves(board, board.occupied[side] & ~(1 << king), checkers | blocks)
    if blocks:
        yield from _drops(board, blocks)


def _responds(board):
    for move in _evasion_candidates(board):
        board.push(move)
        valid = not board.was_suicide() and not _illegal_pawn_mate(board, move)
        board.pop()
        if valid:
            yield move


def _illegal_pawn_mate(board, move):
    # 打ち歩を取れるように見えても、ピンされていれば取れない。
    # 歩打ちの王手は隣接王手で、応手としてさらに駒を打つことはない。
    return (
        move.drop_piece_type == shogi.PAWN
        and board.is_check()
        and next(_responds(board), None) is None
    )


def is_legal_move(board, move):
    """局面は変更しない。打ち歩詰めの判定でも実際の応手を調べる。"""
    if not board.is_pseudo_legal(move):
        return False
    target = board.piece_type_at(move.to_square)
    if target == shogi.KING or (move.drop_piece_type and target):
        return False
    board.push(move)
    valid = not board.was_suicide() and not _illegal_pawn_mate(board, move)
    board.pop()
    return valid


def _mate_after_check(board, tsume, proved=None):
    """王手後の局面で詰みを判定。無駄合の省略は全応手について証明する。

    extended では移動合と成り取りも許す。各合いに少なくとも一つの取り方が必要。
    王手駒は玉に必ず近づくので、この再帰は最大 7 回で終わる。
    """
    responses = _responds(board)
    first = next(responses, None)
    if first is None:
        return True
    extended = tsume == "extended"
    if not tsume or (not extended and not first.drop_piece_type):
        return False
    defender = board.turn
    king = board.king_squares[defender]
    checkers = board.attacker_mask(defender ^ 1, king)
    if checkers.bit_count() != 1:
        return False
    source = checkers.bit_length() - 1
    blocks = _between(king, source)
    if proved is None:
        proved = {}
    # 玉に近い合いから確認し、より長い応酬で同じ局面を何度も調べない。
    for reply in sorted([first, *responses], key=lambda m: abs(m.to_square - king)):
        if not (blocks & (1 << reply.to_square)) or (not extended and not reply.drop_piece_type):
            return False
        board.push(reply)
        valid = False
        for promote in ((False, True) if extended else (False,)):
            take = shogi.Move(source, reply.to_square, promotion=promote)
            if not board.is_pseudo_legal(take):
                continue
            board.push(take)
            if not board.was_suicide() and board.is_check():
                # 移動合の出発升や成りで利きが変わるため、盤面全体を区別する。
                key = board.sfen().split()[0] if extended else reply.to_square
                hands = board.pieces_in_hand[defender]
                previous = proved.setdefault(key, [])
                if any(hands <= larger for larger in previous):
                    valid = True
                elif _mate_after_check(board, tsume, proved):
                    previous.append(hands.copy())
                    valid = True
            board.pop()
            if valid:
                break
        board.pop()
        if not valid:
            return False
    return True


def is_mate(board, tsume=False):
    return board.is_check() and _mate_after_check(board, tsume)


def _checks(board, mates_only=False, tsume=False):
    """合法王手または合法な詰みの手を列挙。開き王手を含む。"""
    for choices in (
        _moves(board, board.occupied[board.turn], shogi.BB_ALL),
        _drops(board, shogi.BB_ALL, checks=True),
    ):
        for move in choices:
            if mates_only and move.drop_piece_type == shogi.PAWN:
                continue
            board.push(move)
            valid = board.is_check() and not board.was_suicide()
            if valid:
                if mates_only:
                    valid = _mate_after_check(board, tsume)
                else:
                    valid = not _illegal_pawn_mate(board, move)
            board.pop()
            if valid:
                yield move


def analyze(sfen=SFEN, tsume=False):
    """全初手を調べ、玉方の全合法応手に詰みがある初手だけを three_ply に載せる。"""
    board, _ = _parse(sfen)
    canonical = board.sfen()
    checks = list(_checks(board))
    immediate = []
    wins = {}
    for first in checks:
        board.push(first)
        if tsume and _mate_after_check(board, tsume):
            immediate.append(first.usi())
            board.pop()
            continue
        tree = {}
        for reply in _responds(board):
            board.push(reply)
            mates = sorted(m.usi() for m in _checks(board, mates_only=True, tsume=tsume))
            board.pop()
            if not mates:
                break  # 逃れが 1 手でもあればこの初手は不正解。
            tree[reply.usi()] = mates
        else:
            if tree:
                wins[first.usi()] = tree
            else:
                immediate.append(first.usi())
        board.pop()
    return dict(
        sfen=canonical, checks=[m.usi() for m in checks], mate_in_one=immediate, three_ply=wins
    )


def _effort(board, line):
    """実演候補を反転数、駒取り数、駒打ち数、盤上移動距離の順で比較する。"""
    flips = captures = drops = distance = 0
    for usi in line:
        move = shogi.Move.from_usi(usi)
        target = board.piece_at(move.to_square)
        flips += int(move.promotion) + int(target is not None and target.is_promoted())
        captures += int(target is not None)
        if move.from_square is None:
            drops += 1
        else:
            src, dst = move.from_square, move.to_square
            distance += abs(src // 9 - dst // 9) + abs(src % 9 - dst % 9)
        board.push(move)
    for _ in line:
        board.pop()
    return flips, captures, drops, distance, line


def select_line(result, first=None, reply=None, final=None):
    """証明済みの 3 手から 1 変化を選ぶ。任意の手を USI で固定できる。"""
    if result["mate_in_one"]:
        raise ValueError("1 手詰めが存在するため、3 手詰めとしては扱わない")
    if not result["three_ply"]:
        raise ValueError("3 手以内に詰まない。持駒と手番も確認すること")
    lines = (
        [a, b, c]
        for a, tree in result["three_ply"].items()
        if first in (None, a)
        for b, leaves in tree.items()
        if reply in (None, b)
        for c in leaves
        if final in (None, c)
    )
    board = shogi.Board(result["sfen"])
    choice = min(lines, key=lambda line: _effort(board, line), default=None)
    if choice is None:
        raise ValueError("指定した指し手に一致する 3 手の詰み筋がない。--json で全候補を確認")
    return choice


def solve(sfen=SFEN, first=None, reply=None, final=None, tsume=False):
    return select_line(analyze(sfen, tsume=tsume), first, reply, final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sfen", default=SFEN, help="引用符で囲んだ SFEN")
    p.add_argument("--fill-hands", action="store_true", help="残りの駒を玉方に追加")
    rules = p.add_mutually_exclusive_group()
    rules.add_argument("--tsume-extended", dest="tsume", action="store_const", const="extended", default=False, help="移動合・成り取りも含めて無駄合を検査")
    rules.add_argument("--tsume", action="store_true", help="終局で確認できた持駒の無駄合を省く")
    p.add_argument("--first", help="初手を USI で指定")
    p.add_argument("--reply", help="玉方の応手を USI で指定")
    p.add_argument("--final", help="詰め手を USI で指定")
    p.add_argument("--json", action="store_true", help="探索結果のみを JSON で表示")
    args = p.parse_args()
    try:
        sfen = fill_hands(args.sfen) if args.fill_hands else args.sfen
        result = analyze(sfen, tsume=args.tsume)
        if args.json and not (args.first or args.reply or args.final):
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if not args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        line = select_line(result, args.first, args.reply, args.final)
    except ValueError as exc:
        p.error(str(exc))
    board = shogi.Board(result["sfen"])
    for usi in line:
        move = shogi.Move.from_usi(usi)
        if not is_legal_move(board, move):
            raise RuntimeError(f"不正な指し手 {usi}")
        board.push(move)
    if not is_mate(board, tsume=args.tsume):
        raise RuntimeError("最終局面で玉が詰んでいない")
    if args.json:
        print(json.dumps({**result, "selected": line}, ensure_ascii=False, indent=2))
    else:
        print("USI", *line)
        print("最終局面", board.sfen())
        if args.tsume and not is_mate(board):
            print("3 手詰めを確認。終局で可能な応手は全て指定規則での無駄合。")
        else:
            print("3 手詰めを確認。最終局面で玉方の合法応手は 0 通り。")


if __name__ == "__main__":
    main()
