"""盤と左右の駒台を観測する正射影 RGB センサー。単位は m、推定は mm。"""
import json
import numpy as np
import mujoco as mj
from PIL import Image
from vision import estimate


def scene(xml):
    marks = '<camera name="top" pos="0 0 .65" orthographic="true" fovy=".4"/>'
    for x in (-.185, .185):
        for y in (-.185, .185):
            marks += f'<geom type="box" pos="{x} {y} .0001" size=".003 .003 .0001" rgba="1 0 1 1"/>'
    return (xml.replace('<worldbody>', '<worldbody>'+marks)
            .replace('.98 .69 .34 1', '.08 .85 .29 1')
            .replace('offsamples="4"', 'offsamples="0"'))


def calibrate(rgb):
    red, green, blue = rgb.transpose(2,0,1)
    v,u = np.where((red>115)&(blue>115)&(green<80))
    points = []
    for x in (-185,185):
        for y in (-185,185):
            sel = ((u-672)*x>0)&((320-v)*y>0)
            if not 60 <= sel.sum() <= 130:
                raise ValueError('corner missing')
            points.append([u[sel].mean(),v[sel].mean(),1])
    return np.linalg.lstsq(points,[[-185,-185],[-185,185],[185,-185],[185,185]],rcond=None)[0]


def measure(rgb, center, method, model):
    transform = calibrate(rgb)
    origin = np.array(center)*1000
    uv = (origin-transform[2]) @ np.linalg.inv(transform[:2])
    x,y = np.round(uv-31.5).astype(int)
    patch = rgb[y:y+64,x:x+64].astype(float)
    red,green,blue = patch.transpose(2,0,1)
    mask = (green>100)&(green>1.5*red)&(green>1.4*blue)
    if not 1500 <= mask.sum() <= 1800:
        raise ValueError('incomplete contour')
    if method == 'ridge':
        delta = estimate(model, mask)
    else:
        v,u = np.where(mask)
        delta = np.array([(u.max()+u.min())/2-31.5,31.5-(v.max()+v.min())/2])*.625
    return [x+31.5,y+31.5,1] @ transform + delta - origin


def snapshot(renderer,d):
    renderer.update_scene(d,camera='top')
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return renderer.render()


class Sensor:
    def __init__(self, m, out, bias=(0., 0.), repair=True, persistent=False):
        self.renderer = mj.Renderer(m, 640, 1344)
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.bias = np.asarray(bias)
        self.repair = repair
        self.persistent = persistent
        self.events = []

    def read(self, d, i, attempt, phase, center, mode, learner):
        rgb = snapshot(self.renderer, d)
        file = f'{i:02d}-{attempt}-{phase}.png'
        Image.fromarray(rgb).save(self.out/file, compress_level=1)
        event = dict(op=i, attempt=attempt, phase=phase, image=file)
        self.events.append(event)
        try:
            delta = measure(rgb, center, mode, learner)
            event.update(x_mm=float(delta[0]), y_mm=float(delta[1]),
                         seen_mm=float(np.linalg.norm(delta)))
            if phase == 'after' and self.repair and attempt == 2 and event['seen_mm'] > 2:
                raise ValueError('再検査でも中心誤差が 2 mm を超えた')
            return delta
        except ValueError as exc:
            event['stop'] = str(exc)
            raise

    def score(self, truth):
        """推定・停止の決定後に評価値を追記する。"""
        event = self.events[-1]
        event['true_mm'] = float(np.linalg.norm(truth))
        if 'x_mm' in event:
            estimate_xy = np.array([event['x_mm'], event['y_mm']])
            event['residual_mm'] = float(np.linalg.norm(estimate_xy - truth))
        (self.out/'observations.json').write_text(json.dumps(self.events, indent=2, ensure_ascii=False))
