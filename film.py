"""実験のフレームと字幕を等速で連結する。"""
import csv
import json
import os
import subprocess as sp
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw
import shogi
from preview import board_panel, font, put, PAPER, INK, AMBER, LIGHT, SOFT

DATA = Path('results_v3')
DEST = Path('submission')
if Path('/mnt/c/Windows/Fonts/meiryo.ttc').exists():
    os.environ.setdefault('SHOGI_FONT','/mnt/c/Windows/Fonts/meiryo.ttc')


def load(file):
    return json.loads((DATA/file).read_text())


def caption(x,y,text,size=30,color=PAPER,limit=1150):
    put(draw,x,y,text,size,color,limit=limit)


def card(number, title, footer):
    global canvas, draw
    canvas = Image.new('RGB',(1280,720),INK)
    draw = ImageDraw.Draw(canvas)
    caption(60,53,f'PHYSICAL AI    /    SHOGI ROBOT                                      {number:02}    /    07',21,LIGHT)
    put(draw,1220,53,'MuJoCo   ・   シミュレーション',20,SOFT,anchor='rm')
    draw.line((60,92,1220,92),fill='#4D687C',width=2)
    caption(60,157,title,45)
    draw.line((60,618,1220,618),fill='#4D687C',width=2)
    caption(60,664,footer,25,SOFT)


def still(duration):
    name = temp/f'{len(parts)}.png'
    canvas.save(name)
    parts.append(['-loop','1','-framerate','20','-t',str(duration),'-i',str(name)])


def clip(case, seconds=None):
    source = DATA/case/'ShogiRobot_preview.mp4'
    parts.append(['-i',str(source)]+(['-t',str(seconds)] if seconds else []))


def crop(file, x, y, size=96):
    u,v = round(672+1.6*x), round(320-1.6*y)
    im = Image.open(DATA/file).crop((u-size//2,v-size//2,u+size//2,v+size//2))
    im = im.resize((276,276),Image.Resampling.NEAREST)
    pen = ImageDraw.Draw(im)
    margin = 138-32*276/size
    pen.rectangle((margin,margin,276-margin,276-margin),outline='white',width=3)
    pen.line((120,138,156,138),fill=INK,width=3)
    pen.line((138,120,138,156),fill=INK,width=3)
    return im


def compose():
    parts.append(['-i', 'clips/PAI応用2_最終課題_OP.mp4', '-vf', 'scale=1280:720'])
    # 説明用の盤図・帯を除いた実演。縦横比を維持し、余白を左右に置く。
    parts.append(['-i', str(DATA/'unseen/ShogiRobot_preview.mp4'), '-vf',
                  'crop=866:552:0:78,scale=-2:720,pad=1280:720:(ow-iw)/2:0:color=0x162A40'])
    plan = load('unseen/plan.json')
    card(1,'取った桂で、三手詰め','例題に５九玉と８七歩を加えた局面。入力は SFEN。初手や応手の指定はない。')
    board = board_panel([shogi.Board(plan['sfen'])],[],0,0).crop((0,55,414,507))
    canvas.paste(board.resize((350,382)),(817,210))
    caption(64,273,'先手番  /  持駒なし',34,LIGHT)
    caption(64,358,'王手は２通り。全応手を調べる。',32)
    caption(64,435,'３五の桂で２三の成桂を取ると、',30)
    caption(64,500,'玉は１二に逃げるしかない。',30,AMBER)
    still(9)
    card(2,'駒の中心は、升の中心からどれだけずれたか','四隅の紫の印で校正。緑の輪郭から１２特徴を取り、リッジ回帰で把持位置を求める。')
    canvas.paste(Image.open(DATA/'unseen/00-1-before.png').resize((730,348)),(60,221))
    canvas.paste(crop('unseen/00-1-before.png',120,80),(872,211))
    event = load('unseen/observations.json')[0]
    caption(821,527,'２三の成桂  /  推定ずれ',24,LIGHT)
    caption(821,571,f"X  {event['x_mm']:+.2f}    Y  {event['y_mm']:+.2f} mm",28,AMBER)
    still(9)
    card(3,'３手を４回の把持に分ける','左は物理軌道の等速再生。駒字は再生時に追加。右は棋譜による説明図。')
    for i,(id_,desc) in enumerate([('p3','成桂を裏返し、先手の駒台へ'),('p5','３五の桂を２三へ。不成'),('p1','後手の玉を１二へ'),('p3','駒台の同じ桂を２四に打って詰み')]):
        y=258+92*i
        caption(66,y,f'{i+1:02}',26,SOFT)
        caption(218,y,id_,37,AMBER if id_=='p3' else LIGHT)
        caption(385,y,desc,33)
    still(8)
    clip('unseen')
    card(4,'先後を入れ替え、今度は桂を成る','別局面の後手番。歩を先に後手の駒台へ移し、桂を反転して９七に置く。')
    for i,(a,b) in enumerate([('１手目','８八銀打'),('２手目','９八玉'),('３手目','９七桂成  /  歩を取る')]):
        caption(70,280+108*i,a,33,SOFT)
        caption(350,280+108*i,b,42,LIGHT if i<2 else AMBER)
    still(6)
    clip('white')
    card(5,'基本形で同じ３０組のずれを比較','各方式９０操作、再把持なし。リッジ回帰では外接矩形に比べ、平均配置誤差が約９２％減った。')
    summary = list(csv.DictReader((DATA/'study/summary.csv').open()))
    for i,row in enumerate(summary[:3]):
        for x,h,v in zip((65,360,589,812,1037),('把持位置','３手成功','操作成功','平均 mm','95%点 mm'),(
                ['固定位置','外接矩形','リッジ回帰'][i],row['solved']+' / 30',row['passed']+' / 90',
                f"{float(row['mean']):.4f}",f"{float(row['p95']):.4f}")):
            if i==0:
                caption(x,260,h,25,SOFT)
            caption(x,347+i*90,v,31,LIGHT if i==2 else PAPER)
    still(10)
    card(6,'駒台でも、置いた後にもう一度測る','白枠は観測範囲、十字は目標。推定ずれが２ mm を超えたら１回だけつかみ直す。')
    for x,j in [(70,1),(660,2)]:
        e=load('retry/observations.json')[2*j-1]
        canvas.paste(crop('retry/'+e['image'],226,160),(x,257))
        caption(x+300,304,['初回','再配置'][j-1],29,LIGHT)
        caption(x+300,392,f"推定 {e['seen_mm']:.3f} mm",24)
        caption(x+300,462,f"真値 {e['true_mm']:.3f} mm",24,AMBER)
    still(8)
    clip('retry',10)
    card(7,'輪郭が欠けたら止める','単色・固定照明での結果。次の課題は、照明変化や指の遮蔽がある画像での検証。')
    canvas.paste(crop('study/ridge-20261220-14-0/00-1-after.png',120,120),(64,242))
    caption(64,564,'１４ mm ずれた銀',25,AMBER)
    for i,t in enumerate(['３・５ mm のずれは２０回すべて復旧','１ mm の１０回は再把持なし','１４ mm で輪郭不足、偏り継続でも停止','別試験で１７４局・３５６手順を完走']):
        caption(410,263+95*i,t,31,LIGHT if i in (0,3) else PAPER)
    still(11)
    parts.append(['-i', 'clips/PAI応用2_最終課題_ED.mp4', '-vf', 'scale=1280:720'])


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        parts=[]
        compose()
        paths=[]
        for i,inputs in enumerate(parts):
            output=temp/f'{i}.mp4'
            if '-vf' in inputs:
                inputs[-1] += ',setsar=1,fps=20'
            sp.run(['ffmpeg','-loglevel','error',*inputs,'-an','-c:v','libx264','-preset','veryfast',
                    '-crf','17','-r','20','-pix_fmt','yuv420p','-threads','6',str(output)],check=True)
            paths.append(f"file '{output}'")
        (temp/'list').write_text('\n'.join(paths))
        sp.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',str(temp/'list'),
                '-c','copy','-movflags','+faststart',str(DEST/'ShogiRobot.mp4')],check=True)
