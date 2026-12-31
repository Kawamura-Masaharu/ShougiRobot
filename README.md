# AI 将棋ロボット　取った桂で、三手詰め

SFEN を入力し、手番側の王手と玉方の全合法応手を探索する。MuJoCo の直交ロボットが両方の手番を受け持つ。初形の駒の種類と所在は既知。把持位置のずれは模擬カメラで測る。実写認識と実機動作は対象外

## WSL 2 で実行

Ubuntu 24.04.4 x86-64、Python 3.12.13, MuJoCo 3.3.7, EGL ソフトウェア描画、FFmpeg 6.1.1 で検証。プロジェクト直下で実行する。OS パッケージが不足する場合は最初の行に `--apt` を付ける。依存版一覧は PDF の検査と保存に使う PyMuPDF を含む

```bash
bash setup_wsl.sh
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip check
bash run_wsl.sh --camera --sfen-file unseen.sfen --fill-hands
```

`out/ShogiRobot_preview.mp4` を開く。入力例は成桂の例題に５九玉と８七歩を加えた派生局面。探索で３五桂から２三成桂を取り１二玉、２四桂打で詰む。最初に取る成桂と最後に打つ桂の物体 ID がともに p3 であることを `moves.csv` で確認出来る。右の盤面は棋譜から描いた説明図。左の駒字は物理ログ再生時に加える

| コマンド | 目的 |
|---|---|
| `bash run_wsl.sh --camera --example white-promotion` | 後手の駒取りと桂成 |
| `bash run_wsl.sh --camera --example redrop-promoted --bias-mm 5` | 最初の操作で駒台への目標を右へ 5 mm ずらし再把持 |
| `bash run_wsl.sh --camera --bias-mm 14 --no-video` | 認識不能で停止する負例。失敗の画像と理由は runs/pending-*/ に残る |
| `bash run_wsl.sh --camera --full --no-video` | 当該局面の 3 方式各 30 回。比較中の再把持は無効 |
| `bash run_wsl.sh --no-video` | 理想マスクで実行。画像描画は不要 |

`--camera` には EGL が必要。`--no-video` は実演動画の生成を省く。成功すると以前の out を runs に退避する。既定の把持位置推定はリッジ回帰。乱数種は `--seed` で指定する

## 自分の問題を入力する

`position.sfen` を UTF-8 の 1 局面に書き換え次のコマンドを実行する。手順を示す `moves` は含めない。サンプルのままでも使える

```bash
bash run_wsl.sh --sfen-file position.sfen
```

端末から直接入力する場合は局面全体を引用符で囲む。次の例では先手の持駒は金 1 枚。残りの駒を玉方に持たせ玉方が１二に歩を合い駒として打つ変化を選ぶ

```bash
bash run_wsl.sh --sfen '8k/9/5R3/9/9/9/9/9/9 b G 1' --fill-hands --reply 'P*1b'
```

この初手は ▲１三飛成。玉の移動 1 通りと合駒 7 通りの全てに ▲２二金打で詰む。`--reply` を省けば実演する手順を自動で決める。`out/analysis.json` には正解初手ごとの全応手と各応手への詰め手が残る

| 入力 | 読み方 |
|---|---|
| 盤面 | 一段目から九段目までを `/` で区切る。各段は９筋から１筋へ並べ、空升の個数を数字で書く |
| 駒 | `K R B G S N L P` は順に玉・飛・角・金・銀・桂・香・歩。大文字が先手、小文字が後手。成桂は `+N`、後手の龍は `+r` |
| 手番 | `b` なら先手、`w` なら後手が攻方。玉方の玉は必須。攻方の玉は省略可 |
| 持駒 | `2GS3p` は先手が金 2 枚と銀 1 枚、後手が歩 3 枚。持駒なしは `-`。既定では記載分だけを使用 |
| `--fill-hands` | 玉を除き、盤上にも持駒にも書かれていない残りの駒を玉方へ追加する。残り全部が玉方の持駒となる問題で使う |
| 手数 | 最後の `1` は手数。省略できる |
| 手順の指定 | `--first`、`--reply`、`--final` に USI を指定出来る。`'3e2c'` は３五から２三、`'2e1c+'` は１三へ移動して成る手、`'N*2d'` は２四桂打 |

### 詰み判定と無駄合

既定は合法手を 1 手ずつ数える。1 手詰めがある局面、3 手以内に詰まない局面、指定した変化が成立しない局面は理由を表示して止まる。複数の正解を許す。余詰や駒余りによる作品の採点を行わない

`--tsume` を付けると遠隔王手に対する持駒の合いだけが残り、どの合駒を打っても王手した同じ駒で成らずに取り続けて詰む場合に、その合駒を省く。初手後にも同じ判定を行う。次の拡張規則とは別に選べる

```bash
bash run_wsl.sh --sfen '7l1/7pk/4R4/9/9/9/9/9/9 b N' --fill-hands --tsume
```

### 移動合と成り取りを含む拡張規則

`--tsume-extended` では単独の遠隔王手に対して全応手が遮断であり、どの遮断にも同じ王手駒による合法な取り返し（成・不成の少なくとも一方）があり、同様の検査で詰むときに終局とする。玉の逃走や王手駒を取る応手があれば省略しない。初手後にも適用する。作意や駒余りを考慮する完全な詰将棋審査ではない

```bash
bash run_wsl.sh --camera --tsume-extended --sfen '7s1/7pk/4R4/9/9/9/9/9/9 b N' --no-video
```

この例では `N*2d 1b1a 5c1c` の後の２一銀の１二への移動合に対し、飛車が成って取ると詰み、不成なら２一に玉が逃げる。`--tsume` では 3 手詰めにならない

## 例題と比較実験

| コマンド | 内容 |
|---|---|
| `bash run_wsl.sh --list-examples` | 収録 18 局の名前と説明 |
| `bash run_wsl.sh` | 基本形。`--king-2a` も使用可 |
| `bash run_wsl.sh --example double-capture` | 金を取らせて銀で取り返し、成る |
| `bash run_wsl.sh --example white-promotion` | 後手番の駒取りと桂成 |
| `bash run_wsl.sh --example branches --reply '2a1a'` | 二つある応手から１一玉を指定 |
| `bash run_wsl.sh --example interpose --no-video` | 合駒を取って成る。映像を省いて数値だけを検証 |
| `bash run_wsl.sh --full --no-video` | 基本形で 3 方式を各 30 試行。回数変更には `--trials 5` などを使用 |
| `.venv/bin/python solve.py --sfen '7k1/9/6G2/9/9/9/9/9/9 b RN' --fill-hands --json` | 探索結果のみを表示 |
| `.venv/bin/python -m unittest -v` | 将棋の規則、例題と派生局面の全変化、物理ログの検査をテスト |

例題では探索後に `examples.json` の手順を選ぶ。指し手を一つでも指定すれば、その指定に一致する変化を探索結果から選ぶ。任意入力では例題の手順を参照しない

## 結果を見る

`out/ShogiRobot_preview.mp4` に動画、`out/moves.csv` に操作ごとの誤差、`out/plan.json` に各駒の初期配置と動作計画、`out/run.npz` に軌道を保存する。比較実験では `benchmark.csv` と `summary.csv` も生成する。実演の検証に合格すると以前の `out/` を `runs/` に退避する。入力を誤っても前回の成功結果は残る。失敗時は端末に表示された保存先を参照する

- 描画には FFmpeg, 日本語フォント、Mesa を使う。EGL が失敗すると OSMesa で再試行する。フォントの場所は `SHOGI_FONT` で指定出来る。描画だけを再試行するには `LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv/bin/python preview.py` を実行する
- [RGB カメラによる全手順の検証結果 (results_v3/rgb.csv)](results_v3/rgb.csv) と [理想マスクの測定結果](results_v3/physics.csv) は 18 例題と 156 派生局面の計 174 局、356 手順である。各手順につき共通の乱数種 1 個を用い、全 1264 操作が合格した。未試験の局面や任意の初期ずれに対する成功率の保証は無い

## 実測値と提出物の再生成

```bash
bash experiment.sh -m unittest -v
bash experiment.sh validate.py
bash experiment.sh study.py runs/new-study
bash experiment.sh check_examples.py --camera --all-lines --generated --jobs 6 --report runs/new-rgb.csv
bash experiment.sh check_examples.py --all-lines --generated --jobs 6 --report runs/new-mask.csv
bash media.sh
```

- `experiment.sh` は EGL とソフトウェア描画を設定する。全 23 テストのうちカメラ 2 件は EGL / OSMesa で有効。study と check_examples の保存先には未使用名を指定する
- `validate.py` は保存済み代表軌道、センサー画像、比較集計、停止記録、応手指定の前後の解の木を照合する。`media.sh` は同梱の results_v3 から動画 / HTML / PDF / ソース ZIP を submission に再生成する。同名ファイルは更新する。実験を変更した場合は固定字幕と考察を実測に照らして見直す。PDF 名の末尾は提出用の仮名
- 評価条件とログ仕様は [MODEL.md](MODEL.md) を参照。ZIP は代表ログ、実測表、停止例を含む。全試行の PNG は study で生成出来る

### HTML レポートと動画

`bash experiment.sh report.py` で `submission/report.html` を生成する。画像とグラフを埋め込んでいるので HTML 単体で閲覧出来る。日本語はメイリオまたは Noto Sans CJK JP を推奨。WSL から Windows の Chrome を起動出来る場合、または Linux に Chromium / Google Chrome がある場合は同じ HTML から A4 の PDF を作成する。手動で印刷する場合は A4, 余白無し、背景グラフィックあり、ヘッダーとフッター無しを指定する

`bash media.sh` は clips 内の講座指定の OP / ED と物理ログから生成した等速映像を使用する。OP の直後は最初の３手の物理描画部分だけを切り出し、縦横比を保って表示する。動画中の駒字、盤図、指令軌道と画像センサーの役割は [MODEL.md](MODEL.md) を参照
