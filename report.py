"""単体で閲覧・印刷できる HTML を出力。ブラウザーがあれば PDF も生成する。"""
import base64
import csv
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from film import DATA, DEST, crop

def rows(file):
    with (DATA/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def png(data):
    return 'data:image/png;base64,'+base64.b64encode(data).decode()

def detail(file,x,y):
    buf=BytesIO()
    crop(file,x,y).save(buf,format='PNG')
    return png(buf.getvalue())

def curves():
    s=np.linspace(0,1,101)
    result=''
    for i,(label,u,color) in enumerate([
        ('位置',10*s**3-15*s**4+6*s**5,'#08766c'),
        ('速度',30*s**2*(1-s)**2,'#19699d'),
        ('加速度',60*s*(1-s)*(1-2*s),'#ac4e24')]):
        x=10+222*i
        h=44 if i==2 else 88
        zero=80 if i==2 else 124
        points=' '.join(f'{x+190*t:.1f},{zero-h*v:.1f}' for t,v in zip(s,u/max(abs(u))))
        result+=f"""<text x="{x}" y="19" fill="{color}">{label}</text>
        <path stroke="#becdce" d="M{x} 31v93h190V31 M{x} {zero}h190" fill="none"/>
        <polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>
        <text x="{x}" y="143">0</text><text x="{x+181}" y="143">T</text>"""
    return result

def generate():
    moves=rows('unseen/moves.csv')
    actions=['２三の成桂を裏返して駒台へ','３五の桂を２三へ。不成','１一の玉を１二へ','駒台の桂を２四へ打って詰み']
    log=rows('study/summary.csv')
    with np.load(DATA/'unseen/run.npz') as trace:
        sel=(trace['op']==0)&(trace['phase']=='rotate')
        count=sel.sum()
        both=trace['contact'][sel].all(axis=1).sum()
        force=trace['force'][sel].mean()
    fields={
        'photo':png((DATA/'unseen/00-1-before.png').read_bytes()),
        'moves':''.join(f"""<tr><td>{r['ply']} 手目</td><td>{r['piece']}</td><td>{a}</td>
              <td>{float(r['carry_mm']):.1f}</td><td>{float(r['error_mm']):.4f}</td></tr>"""
              for r,a in zip(moves,actions)),
        'curves':curves(),'contact':f'{both} / {count}', 'force':f'{force:.2f}',
        'scores':''.join(f"""<tr><td>{name}</td><td>{r['solved']} / 30</td><td>{r['passed']} / 90</td>
              <td>{float(r['mean']):.4f}</td><td>{float(r['p95']):.4f}</td></tr>"""
              for name,r in zip(['固定位置','外接矩形','リッジ回帰'],log)),
        'first':detail('retry/00-1-after.png',226,160),
        'second':detail('retry/00-2-after.png',226,160),
        'stop':detail('study/ridge-20261220-14-0/00-1-after.png',120,120)}
    html=Path('report_template.html').read_text(encoding='utf8')
    for key,value in fields.items():
        html=html.replace('{{'+key+'}}',value)
    assert '{{' not in html
    DEST.mkdir(exist_ok=True)
    target=DEST/'report.html'
    target.write_text(html,encoding='utf8')
    return target

def print_pdf(html):
    chrome=shutil.which('chromium') or shutil.which('google-chrome')
    windows=Path('/mnt/c/Program Files/Google/Chrome/Application/chrome.exe')
    if not chrome and not windows.exists():
        print('report.html をブラウザーから A4、余白なし、ヘッダーなしで印刷してください。')
        return
    def path(p):
        return str(p) if chrome else subprocess.check_output(['wslpath','-w',str(p)],text=True).strip()
    with tempfile.TemporaryDirectory(dir=None if chrome else '/mnt/c/Windows/Temp',ignore_cleanup_errors=True) as tmp:
        work=Path(tmp)
        local=work/'report.html'
        shutil.copyfile(html,local)
        url=local.as_uri() if chrome else 'file:///'+path(local).replace(chr(92),'/')
        subprocess.run([chrome or str(windows),'--headless','--disable-gpu','--disable-background-networking',
            '--no-first-run','--user-data-dir='+path(work/'profile'),'--no-pdf-header-footer',
            '--print-to-pdf='+path(work/'print.pdf'),url],check=True,timeout=90)
        import pymupdf
        with pymupdf.open(work/'print.pdf') as doc:
            assert len(doc)==3, 'A4 ３ページの組版を確認してください'
            doc.set_metadata({})
            doc.save(DEST/'PAI応用2最終課題_omnicampusアカウント名.pdf',garbage=4,deflate=True)

if __name__=='__main__':
    print_pdf(generate())
