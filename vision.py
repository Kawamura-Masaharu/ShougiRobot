"""合成シルエットから駒の中心ずれを推定する。

実カメラの映像処理ではない。MuJoCo の駒の平面姿勢を project に与えて
正射影の 2 値マスクを作る。estimate はマスクだけを使う。駒の基準点は
底辺と先端の中間で、五角形の面積重心とは異なる。単位は mm と rad。
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_SIZE = 64
_MM = 40.0 / _SIZE
_AXIS = (np.arange(_SIZE) + 0.5 - _SIZE / 2) * _MM
_X, _Y = _AXIS[None, :], -_AXIS[:, None]


def project(dx_mm, dy_mm, angle_rad):
    """右が x 正、上が y 正。先手は 0、後手は π。画像の左上が [0, 0]。"""
    # 各画素中心を駒の局所座標に戻し、五角形の内外を判定する。
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    x, y = _X - dx_mm, _Y - dy_mm
    u = np.abs(c*x + s*y)
    v = -s*x + c*y
    return ((u <= 12.5) & (v >= -14.0) & (v <= 14.0 - (4/12.5)*u)).astype(np.uint8)


def _features(mask):
    m = np.asarray(mask, dtype=bool)
    if m.shape != (_SIZE, _SIZE):
        raise ValueError('64 × 64 の 2 値マスクが必要')
    widths = m.sum(axis=1)
    rows = np.flatnonzero(widths)
    if not 40 <= len(rows) <= 50 or not 1500 <= widths.sum() <= 1800:
        raise ValueError('駒 1 枚の輪郭を確認できない')
    # 尖った側を上に統一する。先後の情報も画像から取得する。
    sign = 1 if widths[rows[:4]].sum() < widths[rows[-4:]].sum() else -1
    if sign == -1:
        m = m[::-1, ::-1]
        widths = widths[::-1]
    counts = m.sum(axis=0)
    cols = np.flatnonzero(counts)
    n = widths.sum()
    cx = counts @ _AXIS / n
    cy = widths @ (-_AXIS) / n
    # 各列の上端の斜線が横ずれの情報を含む。底辺の傾きと分けて学習する。
    mid = (cols[0] + cols[-1]) / 2
    core = cols[np.abs(cols - mid) < 16]
    upper = -_AXIS[m[:, core].argmax(axis=0)] + 0.5*_MM
    lower = _AXIS[m[::-1, core].argmax(axis=0)] - 0.5*_MM
    f = [cx, cy, mid*_MM - (40-_MM)/2, n, upper.mean(), lower.mean(),
         upper[:16].mean()-upper[-16:].mean(), lower[:16].mean()-lower[-16:].mean(),
         np.std(lower), upper.max(), lower.min(), lower.max()]
    return f, sign


def _data(size, seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-4, 4, size=(size, 2))
    a = rng.integers(2, size=size)*np.pi + np.deg2rad(rng.uniform(-3, 3, size=size))
    return xy, a


def train():
    """独立に合成した 2,400 枚で XY の 2 出力リッジ回帰を学習する。"""
    xy, angles = _data(2400, 4201)
    feat, sign = zip(*(_features(project(x, y, a)) for (x, y), a in zip(xy, angles)))
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.5))
    return model.fit(feat, xy * np.asarray(sign)[:, None])


def estimate(model, mask):
    """64 × 64 の合成マスクだけから (dx_mm, dy_mm) を返す。"""
    features, sign = _features(mask)
    dx, dy = sign * model.predict([features])[0]
    return float(dx), float(dy)


if __name__ == '__main__':
    from time import perf_counter
    t0 = perf_counter()
    reg = train()
    print(f'CPU training: {perf_counter()-t0:.3f} s')
    xy, angles = _data(1000, 9107)
    pred = np.array([estimate(reg, project(x, y, a)) for (x, y), a in zip(xy, angles)])
    err = np.linalg.norm(pred - xy, axis=1)
    print('Synthetic test n=1000, XY MAE (mm):', np.mean(np.abs(pred-xy), axis=0))
    print('Radial error (mm), mean / P95 / max:', err.mean(), np.percentile(err, 95), err.max())
    assert np.percentile(err, 95) < 0.3
