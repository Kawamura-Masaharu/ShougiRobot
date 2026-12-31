"""SFEN と合法な USI 列を、実体を追跡できる駒台・盤面・把持動作に展開する。"""

from collections import defaultdict

import shogi

from solve import is_legal_move, is_mate

VERSION = 2
HAND_ORDER = "RBGSNLP"
BASE_INDEX = {
    s.upper(): i for i, s in enumerate(shogi.PIECE_SYMBOLS) if s and not s.startswith("+")
}


def square(code):
    if len(code) != 2 or code[0] not in "123456789" or code[1] not in "abcdefghi":
        raise ValueError(f"不正な升 {code}")
    return [round(0.040 * (5 - int(code[0])), 4), round(0.040 * (4 - (ord(code[1]) - 97)), 4)]


def tray(color, slot):
    if not 0 <= slot < 45:
        raise ValueError("駒台の収容数を超えた")
    # 先手は右側、後手は左側。縦 9、横 5 の個別スロット。図では盤の上を先手の進行方向とする。
    s = 1 if color == 0 else -1
    return [round(s * (0.226 + 0.040 * (slot // 9)), 4), round(s * (0.16 - 0.04 * (slot % 9)), 4)]


def make_plan(sfen, line, tsume=False):
    b = shogi.Board(sfen)
    if len(line) != 3:
        raise ValueError("3 手が必要")
    board = {}
    hand = defaultdict(list)
    used = [set(), set()]
    pieces = []
    ops = []
    states = [b.sfen()]
    loc = {}
    owner = {}
    face = {}

    def add(kind, color, promoted, where, xy):
        name = f"p{len(pieces)}"
        pieces.append(
            dict(id=name, kind=kind, color=color, promoted=promoted, location=where, xy=xy)
        )
        loc[name] = xy
        owner[name] = color
        face[name] = promoted
        return name

    def stock(color, kind, name=None):
        slot = next(i for i in range(45) if i not in used[color])
        used[color].add(slot)
        xy = tray(color, slot)
        if name is None:
            name = add(kind, color, False, f"hand{color}:{slot}", xy)
        hand[color, kind].append((slot, name))
        return xy

    def push_action(name, action, dst, color, promoted):
        # 両側の指パッドを共に X 軸で半回転すると表裏と先端方向が反転する。
        # 手首の Z 軸半回転の有無は、先後の変更と表裏の変更との排他的論理和。
        flip = face[name] != promoted
        yaw = (owner[name] != color) != flip
        ops.append(
            dict(
                ply=ply,
                piece=name,
                action=action,
                usi=usi,
                src=loc[name],
                dst=dst,
                color_before=owner[name],
                color=color,
                was_promoted=face[name],
                promoted=promoted,
                flip=flip,
                yaw=yaw,
            )
        )
        loc[name] = dst
        owner[name] = color
        face[name] = promoted

    for sq in shogi.SQUARES:
        p = b.piece_at(sq)
        if p:
            sym = p.symbol().upper()
            code = shogi.SQUARE_NAMES[sq]
            board[sq] = add(sym[-1], p.color, sym.startswith("+"), code, square(code))
    for side in (0, 1):
        for kind in HAND_ORDER:
            for _ in range(b.pieces_in_hand[side].get(BASE_INDEX[kind], 0)):
                stock(side, kind)
    for ply, usi in enumerate(line, 1):
        mv = shogi.Move.from_usi(usi)
        if not is_legal_move(b, mv):
            raise ValueError(f"{ply} 手目が非合法 {usi}")
        color = b.turn
        if mv.to_square in board:
            old = board.pop(mv.to_square)
            kind = pieces[int(old[1:])]["kind"]
            if kind == "K":
                raise ValueError("玉は取れない")
            xy = stock(color, kind, old)
            push_action(old, "capture", xy, color, False)
        if mv.drop_piece_type:
            kind = shogi.PIECE_SYMBOLS[mv.drop_piece_type].upper()
            slot, name = hand[color, kind].pop()  # 直前に取った実体を優先的に使う
            used[color].remove(slot)
            act = "drop"
        else:
            name = board.pop(mv.from_square)
            act = "move"
        xy = square(shogi.SQUARE_NAMES[mv.to_square])
        push_action(name, act, xy, color, face[name] or mv.promotion)
        board[mv.to_square] = name
        b.push(mv)
        if ply != 2 and not b.is_check():
            raise ValueError(f"{ply} 手目は王手ではない")
        states.append(b.sfen())
    if not is_mate(b, tsume=tsume):
        raise ValueError("終局が詰んでいない")
    active = {op["piece"] for op in ops}
    for piece in pieces:
        piece["dynamic"] = piece["id"] in active or not piece["location"].startswith("hand")
    rules = {}
    if tsume:
        rules = dict(tsume=tsume, omitted_drops=not is_mate(b))
    return dict(
        **rules,
        version=VERSION,
        sfen=states[0],
        line=list(line),
        states=states,
        pieces=pieces,
        ops=ops,
    )
