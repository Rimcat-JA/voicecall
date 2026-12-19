# VoiceCall — 自分の声で話せるテキスト通話アプリ

返答を日本語で入力して Enter を押すと、本人の録音をもとに合成した声が **仮想マイク** から出て、通話相手に届く。
Discord などの通話アプリからは、ふつうのマイクで話しているのと同じに見える。個人利用、同時話者 1 人。

```
VoiceCall の入力欄 ─(合成音声)→ CABLE Input (再生デバイス)
                                     │ VB-CABLE が中でつなぐ
                                     ▼
              CABLE Output (録音デバイス = 仮想マイク) → Discord / Zoom / ゲームなど
```
実装仕様 v1.0 (2026-12-18) の M0〜M2 に対応する。

優先順位は **誤送信の防止 → 会話のテンポ → 声質**。マイク入力、相手の録音、文字起こし、LLM による返答生成、
入力途中の自動送信、追加学習は行わない。

> **状態**: モック (fake エンジン) による結合試験と、RX 9070 XT (ROCm / WSL2) での Qwen3-TTS の合成・ベンチマークまで確認済み。
> **VB-CABLE と Discord を通した実通話、NVIDIA (CUDA) 環境は未確認** (末尾の「実機試験チェック欄」を参照)。
> 速度・声質・互換性は実測するまで保証しない。

---

## 構成

```
client/            Windows 端末側 (GUI)
  ui.py            Qt 画面、IME 対応の入力欄、設定ダイアログ
  session.py       要求 ID・待機列・タイムアウト・キャンセルの状態機械 (Qt 非依存)
  audio.py         機器列挙と照合、2 秒リングバッファ、出力ストリーム 1 本だけの再生
  transports.py    QWebSocket 版 / websockets 版 (テスト・ベンチ用) の通信路
  launcher.py      ローカル起動時に推論サーバーを子プロセスで起動
  config.py        設定 (機器名・音量・相槌の定型文・接続方式のみ) の保存
server/            推論サーバー
  app.py           FastAPI WebSocket、認証、1 接続の管理、受信と送信は別タスク
  worker.py        推論専用スレッド 1 本で直列実行
  audioproc.py     モノラル化 → 48 kHz → クリップ → PCM16LE
  engines/         fake (正弦波) と qwen (Qwen3-TTS) の共通インターフェース
shared/            両側で使う通信仕様、区間分割、WAV 検証
tests/             単体・モック結合・障害注入・IME・情報保護・任意の GPU 試験
benchmarks/        応答時間の測定
requirements/      依存関係 (*.in が入力、*.lock.txt が固定版)
```

クライアントと推論サーバーは別プロセスで、仮想環境も分ける。同じ PC でも同じプロトコル
(`ws://127.0.0.1:8765/v1/session`) を使う。

---

## 1. 最短起動 (M0: fake エンジン、GPU・録音・VB-CABLE 不要)

PowerShell で、このフォルダーに移動してから実行する。

```powershell
py -3.12 -m venv .venv-dev
```

```powershell
.\.venv-dev\Scripts\python -m pip install -r requirements\dev.lock.txt
```

```powershell
.\.venv-dev\Scripts\python -m pytest -q
```

```powershell
.\.venv-dev\Scripts\python -m client --local --engine fake
```

- クライアントが fake サーバーを子プロセスとして起動し、一時トークンを環境変数で渡して接続する。
- 画面上部に「テスト音 (fake エンジン)」と表示される。起動時に自動では何も鳴らさない。
- VB-CABLE が入っていれば「CABLE Input」を自動で選び、接続と同時に **仮想マイクに出力** する状態になる
  (赤い表示「● 仮想マイクに出力中」)。VB-CABLE がなければ「試聴のみ」のまま、その旨を表示する。
- 入力欄に文字を入れて Enter を押すと、文字数に比例した長さの低音量の正弦波が仮想マイクから出る。
  自分だけで聞きたいときは「試聴のみに切り替え」を押す (設定 → 機器 で「試聴先」にヘッドホンを選んでおく)。

> 仮想環境のパスが長すぎると、`sounddevice` が PortAudio の DLL を読み込めないことがある (`error 0xce`)。
> その場合は `C:\vc\.venv-dev` のような短いパスに仮想環境を作る。

---

## 2. 通話経路の設定 (手作業。アプリは OS や通話アプリの設定を変更しない)

1. [VB-CABLE](https://vb-audio.com/Cable/) を公式配布から導入する。OS の既定の出力はヘッドホンのままにする。
2. アプリの 設定 → 機器 で
   - 「試聴先 (ヘッドホン)」= 自分のヘッドホン
   - 「仮想マイク (CABLE Input)」= 再生デバイス **CABLE Input (VB-Audio Virtual Cable)**
   を選んで「機器を適用」。未設定のときは起動時に自動で選ぶ (WASAPI → DirectSound → MME の順に、48 kHz で開けるもの)。
   同じ機器は選べない。
3. 通話アプリのマイクを仮想マイクにする。Discord デスクトップ版なら 設定 → 音声・ビデオ で
   - 入力デバイス = 録音デバイス **CABLE Output (VB-Audio Virtual Cable)**
   - 出力デバイス = ヘッドホン
   物理マイクは使わない。どのアプリでも使いたい場合は、Windows の サウンド設定 → 入力 で既定の録音デバイスを
   CABLE Output にする (アプリはこの設定を変更しない)。
4. 通話に参加する前に、Discord のマイクテストで確認する。短い相槌や語頭が消える場合だけ、
   「入力感度を自動調整」「ノイズ抑制」「自動ゲイン調整」を **1 つずつ** 切り替えて比べる。
5. 「仮想マイクに出力中」で送信すると Discord の入力メーターが反応し、「試聴のみに切り替え」にすると
   **反応しない** ことを確認する。通知音や相手の声が入力に戻る場合は、Windows の既定の出力デバイスと、
   CABLE Output の「このデバイスを聴く」が無効かを確認する。

アプリ側の安全策:

- 起動時の出力先は 設定 → 機器 の「起動直後から仮想マイクに出力する」で決める (既定はオン)。
  オンの場合、接続完了・再接続・機器変更の後は、いったん止めてから仮想マイクへの出力に戻る。
  切断中・タイムアウト・機器エラーの後は何も出さず (試聴のみ)、再接続して初めて仮想マイクに戻る。
- 出力ストリームは常に 1 本で、試聴先と通話先が同時に鳴ることはない。出力先を変える前に必ず全停止する。
- 機器はホスト API・名前・チャンネル数で照合する。見つからない場合や重複している場合は再選択を求め、
  既定の出力へ自動で切り替えることはしない。
- 「● 仮想マイクに出力中」は赤い背景と文字で常に表示される。

---

## 3. 本人の声で 1 往復 (M1: Qwen3-TTS)

### 3.1 推論サーバーの環境 (Windows ネイティブ + NVIDIA)

PyTorch は GPU とドライバーに合わせて **先に** 入れる。コマンドは [PyTorch 公式](https://pytorch.org/get-started/locally/)
で選ぶ (下は CUDA 12.8 の例)。

```powershell
py -3.12 -m venv .venv-server
```

```powershell
.\.venv-server\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv-server\Scripts\python -m pip install -r requirements\server-qwen.windows.lock.txt
```

`qwen-tts 0.1.1` は `transformers==4.57.3` と `accelerate==1.12.0` に固定されている (固定版ファイルに反映済み)。
FlashAttention は必須ではない。初回はモデルを Hugging Face からダウンロードする。

Windows ネイティブで依存関係が解決しない場合は、サーバーだけを WSL2 で動かす (§6.4 と同じ手順。
クライアントは `--wsl` で接続し、表示は「ローカル (WSL2)」になる)。

**モデルの revision を記録する**: ダウンロード後、
`%USERPROFILE%\.cache\huggingface\hub\models--Qwen--Qwen3-TTS-12Hz-0.6B-Base\snapshots\` の下にあるフォルダー名
(コミットハッシュ) を控え、以後は `--revision <ハッシュ>` で固定する。

### 3.2 起動

クライアントの 設定 → 接続 で「ローカル」、エンジン「qwen」、サーバーの Python に
`.venv-server\Scripts\python.exe` を指定し (追加引数の例: `--revision <ハッシュ>`)、「保存して再接続」。
または、次のように起動する。

```powershell
.\.venv-dev\Scripts\python -m client --local --engine qwen
```

サーバーを手動で起動して確認する場合は、次のようにする (トークンは環境変数で渡す)。

```powershell
$env:VOICECALL_TOKEN = (.\.venv-server\Scripts\python -m server --gen-token)
```

```powershell
.\.venv-server\Scripts\python -m server --engine qwen --revision <ハッシュ>
```

主な引数は `--device auto|cuda:0|cpu`、`--dtype auto|bfloat16|float16|float32`、`--attn sdpa|eager|flash_attention_2`。
dtype は既定で GPU に合わせて選ぶ (bf16 に対応していれば bfloat16、対応していなければ float16)。

### 3.3 声の登録と最初の確認

1. 本人が用意した **単独話者** の WAV と、その **正確な書き起こし** を用意する。
   録音は雑音や BGM の少ない自然な日本語で、10〜20 秒を推奨する。
   受け付ける形式は PCM16 / モノラル / 16〜48 kHz / 3〜30 秒 / 4 MiB 以下。
2. 設定 → 声の登録 で WAV を選び、書き起こしを入力して「登録する」。ピークが飽和している場合は警告が出る。
   ファイル名やパスはサーバーに送らない。
3. 「試聴のみに切り替え」を押してから「テスト発話「聞こえますか？」(試聴先のみ)」で、まず自分だけで聞く。
4. 問題なければ「仮想マイクに出力」に戻し、Discord のマイクテストか通話テストの相手に送る。

---

## 4. 使い方

| 操作 | 挙動 |
|---|---|
| Enter | 確定済みの文章を送信。空白だけなら無視 |
| Shift+Enter | 改行 |
| 日本語 IME | 変換中の Enter と、確定に使った同じ Enter では送信しない。キーリピートの Enter も無視。マウスで確定した後は次の Enter で送信 |
| F1〜F5 | 相槌 (既定: うん / そうなんだ / なるほど / ちょっと待ってね / ありがとう)。アプリにフォーカスがあるときだけ動作 |
| Esc / 全停止 | 再生中・生成中・待機中をすべて破棄。入力欄の未送信の文章は残る |
| 送信失敗 | 原文をメモリ上の復元欄に残す。自動再送はしない。入力欄に下書きがあれば戻さない |

- 1 件は 200 文字まで。待機は実行中の 1 件を除いて 3 件まで。超えたときは下書きを残し、理由を表示する。
- 長文は句点・疑問符・感嘆符・改行で区切り、60 文字を超える部分は読点・空白、最後は文字の境界で区切る。
  qwen では 1 つの区間の中でも生成しながら 320 ms 分ずつ送る (逐次生成)。Esc を押すと生成も約 50 ms で止まる。
- **相槌**: 設定 → 相槌 で「試聴」(試聴のみモードで生成して聞く) →「登録」すると、以後はメモリ上の PCM を即座に再生する。
  生成待ちの通常文より先に鳴らせる。再生中の発話には重ねない (必要なら Esc で止める)。
  未登録の相槌は通常の合成として送る。声を登録し直すと相槌は無効になる。
- 「プロファイル解除」は手元の参照を捨て、接続を閉じてサーバー側の参照も破棄させる。再接続した後は再登録が必要。

---

## 5. リモート推論 (Vast.ai)

参照音声・書き起こし・発話文は **貸出先のマシンで処理される**。SSH は通信経路を保護するが、ホスト側から
閲覧されるリスクは残る。有料インスタンスの契約・起動・課金の確認・削除は利用者が行う。

1. Vast.ai で、SSH に対応した NVIDIA インスタンスを利用者が選んで起動する。
2. 手元でトークンを作り、ファイルに保存する (このファイルは Git に入れない)。
   ```powershell
   .\.venv-dev\Scripts\python -m server --gen-token | Out-File -Encoding ascii -NoNewline voicecall.token
   ```
3. Vast の接続情報からホスト・ポート・ユーザーを確認する。初回接続時に SSH のホスト鍵 (フィンガープリント) を確認する。
   コードとトークンを転送する (大文字の部分を置き換える。仮想環境のフォルダーは送らない)。
   ```powershell
   scp -P SSH_PORT -r client server shared benchmarks tests requirements pyproject.toml USER@HOST:~/voicecall/
   ```
   ```powershell
   scp -P SSH_PORT voicecall.token USER@HOST:~/voicecall/voicecall.token
   ```
4. インスタンス上 (Linux) で環境を作る。最初は fake で接続を確認する。
   ```sh
   cd ~/voicecall && chmod 600 voicecall.token
   python3.12 -m venv .venv-server && . .venv-server/bin/activate
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128   # GPU に合わせる
   pip install -r requirements/server-qwen.linux.lock.txt
   python -m server --engine fake --token-file voicecall.token
   ```
5. 手元で SSH ポート転送を張る (推論ポートは外部に公開しない。サーバーはループバックでしか待ち受けない)。
   ```sh
   ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 -p SSH_PORT USER@HOST
   ```
6. 手元のクライアントをリモートとして起動する。画面には「リモート」と表示され、声の登録前に処理場所の確認が求められる。
   ```powershell
   .\.venv-dev\Scripts\python -m client --remote --token-file .\voicecall.token
   ```
7. fake で送受信を確認できたら、サーバーを `python -m server --engine qwen --token-file voicecall.token --revision <ハッシュ>` で起動し直す。
8. **終了時**: クライアントを閉じてセッションを終える → インスタンス上のサーバーを止める (Ctrl+C) → SSH トンネルを止める →
   Vast のコンソールで課金状況を確認する。
   - **停止 (Stop) 中もストレージ料金が発生しうる** ([料金と停止中の扱い](https://docs.vast.ai/guides/pricing))。
     不要になったインスタンスは **削除 (Destroy)** する。
   - 削除するとディスク上のデータ (モデルのキャッシュ、コード、トークンファイル) は消え、復元できない。
     先に `rm ~/voicecall/voicecall.token` を実行してから削除する。
   - サーバーは参照音声・書き起こし・発話文をディスクに保存しない (メモリ上のみ)。ただし GPU メモリが完全に消去される保証はない。

---

## 6. AMD Radeon RX 9070 XT (ROCm) — 同じ PC の WSL2 で動かす

Windows の GUI・VB-CABLE・Discord はそのまま使い、推論サーバーだけを同じ PC の WSL2 (Ubuntu) で動かす。
処理は手元の PC で完結するので、画面には「ローカル (WSL2)」と表示され、貸出先についての警告は出ない。

**AMD の公式対応 (2026-12-19 に確認。ROCm on Radeon のドキュメントは 7.2.1 まで)**

| 項目 | 内容 |
|---|---|
| ROCm / PyTorch | ROCm 7.2.1 / PyTorch 2.9.1 (公式の本番版) |
| WSL2 | RX 9070 XT は対応。Windows 側のドライバーは「AMD Software: Adrenalin Edition for WSL2」(対応表では 26.1.1、トップページでは 26.2.2 を ROCDXG の本番対応版として案内)。Ubuntu 24.04.2 / 22.04 |
| Linux を直接起動 | Ubuntu 24.04.4 (HWE)、22.04.5 (HWE)、RHEL 10.1 |
| Python | 3.12 (Ubuntu 24.04) |
| numpy | この torch は numpy 2 と互換性がないため **1.26.4** を使う (`requirements/server-qwen.rocm.linux.lock.txt` に反映済み) |

出典: [Linux の対応表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)、
[WSL の対応表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)、
[PyTorch の導入 (Linux)](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html)。
**WSL 用の導入手順ページは確認時点で 404 だった**。ドライバーと ROCm の導入は、AMD の
[ROCm on Radeon ドキュメント](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/index.html) の最新の WSL 手順に従う。

### 6.1 準備 (利用者が行う。アプリはドライバーや OS の設定を変更しない)

1. Windows に「AMD Software: Adrenalin Edition for WSL2」の対応版を入れる (上の表を参照)。
2. WSL2 と Ubuntu 24.04 を入れる (PowerShell を管理者として実行)。
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
3. Ubuntu の中でリポジトリを取得し、ROCm 7.2.1 と librocdxg 1.2.2 を入れる (`sudo` のパスワードを聞かれる)。
   ```sh
   git clone https://github.com/Rimcat-JA/voicecall.git ~/voicecall
   bash ~/voicecall/scripts/wsl_rocm_setup.sh
   ```
   スクリプトの内容: 基本パッケージ → `amdgpu-install 7.2.1.70201` (`--usecase=rocm --no-dkms`) →
   [librocdxg](https://github.com/ROCm/librocdxg) 1.2.2 → `render`・`video` グループへの追加。
4. PowerShell で `wsl --shutdown` を実行してから Ubuntu を開き直し、GPU が見えることを確認する。
   ```sh
   /opt/rocm/bin/rocminfo | grep -E "Marketing Name|gfx"     # AMD Radeon RX 9070 XT / gfx1201 が出れば成功
   ```

**確認済み (2026-12-19)**: Windows 11、ドライバー 32.0.32031.5009、Ubuntu 24.04.5 (WSL カーネル 6.18)、ROCm 7.2.1、
librocdxg 1.2.2 で、`rocminfo` に gfx1201 が表示され、PyTorch から GPU を使えた。

### 6.2 推論サーバーの環境 (Ubuntu の中)

```sh
cd ~/voicecall
python3.12 -m venv .venv-server && . .venv-server/bin/activate
pip install --upgrade pip wheel
# AMD 配布の ROCm 7.2.1 用 wheel (Ubuntu 24.04 / Python 3.12)。URL は AMD の導入ページのもの
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torchaudio-2.9.0%2Brocm7.2.1.gite3c6ee2b-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/triton-3.5.1%2Brocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl
pip install torch-2.9.1+rocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl \
            torchaudio-2.9.0+rocm7.2.1.gite3c6ee2b-cp312-cp312-linux_x86_64.whl \
            triton-3.5.1+rocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl
pip install -r requirements/server-qwen.rocm.linux.lock.txt
rm -f *.whl
```

WSL の手順に、torch を入れた後の追加作業 (ライブラリの差し替えなど) があれば、それにも従う。

### 6.3 確認 (この順に。ROCm の確認とモデルの確認を分けて記録する)

```sh
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -c "import torch; a=torch.randn(1024,1024,device='cuda'); print((a@a).sum().item())"
VOICECALL_GPU_TEST=1 \
VOICECALL_TEST_WAV=/mnt/c/Users/<ユーザー名>/Downloads/voicecall_voice/voice_A.wav \
VOICECALL_TEST_TRANSCRIPT="$(cat /mnt/c/Users/<ユーザー名>/Downloads/voicecall_voice/voice_A.txt)" \
  python -m pytest -q tests/test_gpu_qwen.py -s      # 短文 1 件 → 連続 20 件
```

1 行目で `True` と GPU 名が出れば ROCm は動いている。3 行目でモデルの読み込み時間、初回の生成時間、20 件連続の時間が出る。

### 6.4 起動と接続

1. Windows 側でトークンを作る (このファイルは Git に入れない)。
   ```powershell
   .\.venv-dev\Scripts\python -m server --gen-token | Out-File -Encoding ascii -NoNewline $env:USERPROFILE\voicecall.token
   ```
2. Ubuntu 側でサーバーを起動する。最初は fake で接続を確認し、次に qwen にする。
   ```sh
   cd ~/voicecall && . .venv-server/bin/activate
   python -m server --engine fake --token-file /mnt/c/Users/<ユーザー名>/voicecall.token
   python -m server --engine qwen --attn sdpa --token-file /mnt/c/Users/<ユーザー名>/voicecall.token
   ```
3. Windows 側でクライアントを起動する。
   ```powershell
   .\.venv-dev\Scripts\python -m client --wsl --token-file $env:USERPROFILE\voicecall.token
   ```
4. 設定 → 声の登録 で `voice_A.wav` と `voice_A.txt` を登録し、「試聴のみに切り替え」→ テスト発話で確認する。

- attention は標準の `sdpa` から試し、問題があれば `--attn eager` を試す。CUDA 専用の拡張 (FlashAttention など) は使わない。
- Windows から `127.0.0.1:8765` に届かない場合は、WSL のネットワークを mirrored モードにする
  (`%USERPROFILE%\.wslconfig` の `[wsl2]` に `networkingMode=mirrored` を書き、`wsl --shutdown`)。
  WSL2 の既定 (NAT) モードで、Windows から `127.0.0.1:8765` に接続できることを確認した (2026-12-19)。
- 別の選択肢として、AMD の対応表では **Windows ネイティブ** でも RX 9070 XT と PyTorch 2.9 (ROCm 7.2.1、Python 3.12) に対応している
  ([Windows の対応表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html))。
  WSL2 で問題が出た場合に試せる (未確認)。

## 7. テストとベンチマーク

```powershell
.\.venv-dev\Scripts\python -m pytest -q
```

| 試験ファイル | 内容 (仕様 §7 との対応) |
|---|---|
| `test_shared.py` | 通信仕様 (UUID・サイズ上限・フレーム検証)、区間分割、WAV 検証、48 kHz 変換、非有限値の拒否 |
| `test_server.py` | 不正トークン・Origin・2 接続目の拒否、fake の長さと順序、登録、旧 voice_id、GPU OOM、BUSY、停止の冪等性、ログに本文やトークンを出さないこと |
| `test_player.py` | 60 ms のプリロール、短い最終区間の即時再生、音切れの集計、2 秒の上限、abort、出力 1 本、既定出力への切り替えをしないこと、機器の抜去 |
| `test_integration.py` | **CPU のみ**: 実サーバー + 実 WebSocket + メモリ出力でサンプル数と順序を確認。**停止競合** (受信前・再生中・end 直後、遅れて届くフレームの投入)。**異常系** (欠番、切断、タイムアウト、OOM、機器の抜去)。**音声経路** (試聴は試聴先だけ、送信は通話先だけ)。相槌 |
| `test_ui.py` | **日本語入力**: 「きょう」→「今日」の確定で 0 件、次の Enter で 1 件。マウスでの確定、長押し、Shift+Enter、空文、200/201 文字、満杯時の下書き保護。起動時に自動発話しないこと |
| `test_privacy.py` | **情報保護**: 子プロセスのサーバー (DEBUG ログ) で固有のテスト文とトークンを使い、通常時とエラー時のログ、保存した設定、作業ディレクトリに残っていないことを検査 |
| `test_launcher.py` | クライアントが異常終了したときにサーバーの子プロセスが残らないこと |
| `test_gpu_qwen.py` | 任意 (`VOICECALL_GPU_TEST=1`): 実モデルで短文 1 件と連続 20 件 |

**ベンチマーク** (起動中のサーバーに接続して測る。既定はメモリ出力を実時間で駆動するので、音声機器は不要):

```powershell
$env:VOICECALL_TOKEN = (.\.venv-dev\Scripts\python -m server --gen-token)
```

```powershell
Start-Process -NoNewWindow .\.venv-server\Scripts\python -ArgumentList "-m","server","--engine","qwen"
```

```powershell
.\.venv-dev\Scripts\python -m benchmarks.latency --wav ref.wav --transcript-file ref.txt --label local-cuda --json bench.json
```

実機 (試聴先) に出して測る場合は `--device "ヘッドホンの名前の一部"` を付ける (出力は試聴モードだけ)。
ウォームアップ 3 回の後、5 つの文を各 10 回送る。初回の発話は別に集計する。出力する値は、先頭 PCM の受信と出力開始予定の
中央値と p95、再生終了、実時間係数、音切れ、登録済みの相槌、停止の時間。最大 VRAM はサーバーログの `vram_peak_mb` を見る。
相手側に届くまでの遅延は、別の端末で実際に通話して評価する。

### 測定結果

**モック (実機の性能ではない)**: fake エンジン、擬似遅延 0.15 s/区間、メモリ出力 (実時間駆動)、Windows 11、同一 PC。
`--runs 3 --warmup 1` での値。

| 項目 | 結果 | 目標 |
|---|---|---|
| 送信 → 出力開始 中央値 / p95 | 172 ms / 188 ms | 1000 / 2000 ms |
| 登録済み相槌 → 出力開始 中央値 | 16 ms | 100 ms |
| 停止 (ローカル abort) | < 1 ms | 100 ms |
| 音切れ | 0 回 | — |

**実機**: 結果は次の表に記録する。

| 日付 | 機器 / GPU | モデル / revision | 接続 | 出力開始 中央値 / p95 | RTF | 相槌 | 停止 | 音切れ | 最大 VRAM |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | Ryzen 7 9800X3D + RX 9070 XT (16 GB)、ROCm 7.2.1、WSL2 | 0.6B-Base / `5d83992` (bf16、MIOpen なし) **逐次生成、プリロール 500 ms** | Windows クライアント → WSL2 (localhost) | **727 / 834 ms** | 1.08 | 16 ms | < 1 ms (ローカル abort)、サーバー応答 47 ms | 0 | 3.0 GB |
| 2026-12-19 | 同上 | 同上 (文全体を生成してから送信。逐次化前) | 同上 | 2070 / 3134 ms | 0.96 | 38 ms ※ | < 1 ms (ローカル abort) | 0 | 3.1 GB |
| | | | | | | | | | |

※ 相槌は `--runs 3` で計測した値。そのほかは `--runs 10 --warmup 3`、メモリ出力 (実時間駆動)、参照音声は本人の 12 秒の録音。

**RX 9070 XT (WSL2) で分かったこと**

- 文ごとの出力開始の中央値は、「うん、聞こえてるよ」1.38 秒、「明日は大学があるよ」1.59 秒、「午後3時に川崎駅で会おう」2.38 秒、
  「そのPRはあとで確認するね」2.44 秒、「ちょっと待って、今調べてみるね」2.44 秒。
- **逐次生成で目標を達成** (出力開始 中央値 727 ms / p95 834 ms、音切れ 0 回)。逐次化前は 2070 / 3134 ms で未達だった。
  - サーバーに最初の音声が届くまで約 360 ms (最初の 4 フレーム = 320 ms 分の生成と変換)。
  - 生成速度が再生速度とほぼ同じ (実時間係数 0.9〜1.3 で揺れる) ため、クライアントは 500 ms ためてから再生する。
    60 ms では出力開始 383 ms だが音切れが 30 文で 83 回、300 ms では 68 回、500 ms で 0 回だった。
  - 生成中の停止は、フレームごとに確認するので約 50 ms で GPU が空く。
- 短い返事は登録済みの相槌 (F1〜F5) なら 40 ms 前後で出せる。
- 初回は ROCm がカーネルをコンパイルするため数分かかる (`~/.cache/comgr` にキャッシュされ、2 回目以降は不要)。
- MIOpen を使うと 1 文 52 秒かかった (生成長が変わるたびに畳み込みカーネルの探索が走る)。サーバーは ROCm では MIOpen を無効にする。
- モデルの読み込みは約 10 秒、声の登録は 1.5〜2 秒。
- サンプリングで終端が出ず話し続けることがある (「聞こえますか？」で 13.6 秒)。生成長は文字数から上限を決めて打ち切る
  (1.5 秒 + 1 文字 0.35 秒)。
- さらに速くするための候補 (M3): 生成を実時間より十分速くする (`torch.compile`・CUDA/HIP Graphs で 1 フレーム 16 回の
  小さな推論の呼び出し負荷を減らす) と、プリロールを短くできる。1.7B と 0.6B の比較。

目標を達成できなかった場合は、先頭区間の長さ、推論時間 (サーバーログの `first_frame_ms`・`gen_s`)、
転送時間 (先頭 PCM − サーバーの first_frame_ms)、再生待ち (出力開始 − 先頭 PCM) に分けて記録する。
短文の自然さ、声の近さ、数字と固有名詞の読みは、本人が試聴して判断する。

---

## 8. 実機試験チェック欄

- [ ] VB-CABLE を入れた状態で起動すると、CABLE Input が自動で選ばれ「仮想マイクに出力中」になる
- [ ] 「仮想マイクに出力中」で送ると Discord の入力メーターが反応し、「試聴のみ」では **反応しない**
- [x] 物理マイクを使わずに、通話相手に声が届く (2026-12-19、X のブラウザー通話。WSL2 の qwen、参照音声 voice_A)
  - 相手の評価: 「結構自然」「言われなければ AI だと気づかない」「AI と言われると、イントネーションが少しおかしい気がする」
- [ ] 相手の声と Windows の通知音が CABLE に回り込まない
- [ ] Windows の MS-IME (と Google 日本語入力など) で、変換確定の Enter で送信されない (キーボードとマウスでの確定の両方)
- [ ] 送信中に Esc を押すと 100 ms 以内に止まり、止めた音声が後から鳴らない
- [ ] 再生中に出力機器が消えると全停止して「試聴のみ」に戻り、既定の出力からは鳴らない
- [ ] サーバーを止める・SSH を切ると全停止し、「試聴のみ」に戻る。再接続後は再登録が必要になる
- [ ] Qwen で「聞こえますか？」を試聴し、その後で通話テストに送る
- [ ] 登録済みの相槌が Discord の自動入力感度で頭切れしない
- [x] ベンチマークを実行し、上の表に記録する (ROCm / WSL2。ローカル CUDA と Vast は未実施)
- [ ] `server.log` (`%APPDATA%\VoiceCall\server.log`) と設定ファイルに本文・書き起こし・トークンが含まれない

---

## 9. 設計上の判断と、仕様書からの補足

- **起動直後から仮想マイクに出力 (仕様 §2 からの変更)**: 仕様書では「初回・再起動・デバイス変更・切断後は必ず試聴のみ」だったが、
  利用者の判断で、既定では接続と同時に仮想マイク (CABLE Input) へ出力する。設定でオフにすると仕様書どおり試聴のみから始まる。
  起動時の自動発話はしない、試聴先と仮想マイクを同時に鳴らさない、既定の出力に切り替えない、という約束は変えていない。
- **エラーコード `BAD_REQUEST` を追加**: 形式が不正なメッセージ (空文、201 文字以上、未知の type、クライアントからのバイナリ) に使う。
- **テスト専用の ready**: `{"type":"ready", ..., "test": true}`。クライアントは hello の engine が `fake` のときだけ受け入れる
  (実モデルへの暗黙の切り替えを防ぐ)。
- **送信失敗時の待機列**: 失敗した文と待機中の文は **すべて** 復元欄に移し、待機列は空にする
  (失敗した文を飛ばして次の文が流れると、会話の意味が変わるおそれがあるため)。
- **背圧**: サーバーは送信待ちの音声を 100 フレーム (2 秒) までに制限し、それを超えると生成側が待つ。制御メッセージは
  優先キューで送るので、受信ループは止まらない。クライアントは再生用のリングバッファを 2 秒に制限し、受信済みで
  まだ再生していない音声は最大 90 秒分までメモリに保持する (1 件 200 文字の上限で十分に収まる)。
  プロトコル v1 にはフロー制御のメッセージがないため、TCP の受信は止めない。
- **逐次生成 (仕様 §4「完成波形の分割転送」からの拡張)**: qwen-tts 0.1.1 には逐次出力の API がないため、talker の forward に
  フックを付けて各ステップのコーデックフレームを受け取り、4 フレーム (320 ms) ごとに左文脈 100 フレーム付きでデコードして送る。
  デコーダーは因果的なので、一度に変換した結果との差は SNR 約 32 dB、区切りの段差は通常のサンプル差より小さい。
  停止・終端・長さ上限ではフックから例外で抜け、qwen-tts が最後に行う全体の再デコードを省く。
  サーバーは断片を `StreamingResampler` で 48 kHz に逐次変換し (一括変換との差 1e-4 未満)、1920 バイトのフレームに詰め直す。
  登録直後に捨てる合成を 1 回行い、最初の発話の初期化待ち (約 0.9 秒) をなくす。
- **語尾の処理 (qwen のみ)**: モデルの出力は、音が消えきらないうちに終わるか、数十 ms で完全な無音に落ちる。そのため
  サーバーの `TailShaper` が文末の 40 ms をフェードさせ、約 −55 dBFS の小さな雑音 (部屋の音) を発話の最後に 350 ms、
  途中の文末に 120 ms 足す。長い文を途中で区切った所には付けない。`--no-tail` で無効にできる (比較用)。
  通話アプリのノイズ抑制が部屋の音を消すことはある。
- **1.7B とプリロール**: 1.7B は RTF が約 1.3〜1.7 (1.7B のサーバーを 2 つ常駐させた状態、短文 22 文) で、
  プリロール 500 ms では音切れが起きやすい。到着時刻からの計算で、音切れのあった文は 500 ms で 11/22、700 ms で 1/22、
  1000 ms で 0/22 (語尾の処理なしの 500 ms でも 9/22)。長い文ほど不足が積み重なる。
- **プリロール 500 ms (仕様 §4 の 60 ms からの変更)**: 上の実測による。設定 → 機器 で 20〜1500 ms に変えられる。
  終わりまでメモリにある相槌とテスト音は、待たずにすぐ鳴る。
- **出力ストリームの維持**: モードを選んでいる間は出力ストリームを開いたままにし (無音を出し続ける)、発話ごとの
  開き直しによる遅延を避ける。Esc では abort してバッファを捨てる。
- **出力開始の時刻**: PortAudio の `outputBufferDacTime` が取れればそれを使い、取れなければコールバックの時刻で代用する
  (画面とベンチマークの出力に明記する)。
- **子プロセスの後始末**: ローカル起動のサーバーには `--parent-pid` を渡し、クライアントが異常終了しても自分から終了させる
  (Windows では同期パイプの読み取り待ちが起動処理を止めてしまうため、標準入力の監視は使わない)。
- **ログの伏字**: サーバーは全ハンドラーにフィルターを付けてトークンと `Authorization` の値を伏せ、websockets のロガーは
  INFO 以上に固定する (DEBUG のときにハンドシェイクのヘッダーが出力されることを試験で確認したため)。

## 10. プライバシー

- 記録するのは所要時間、文字数、エラーコード、機器の種別などだけ。本文、参照音声、書き起こし、音声特徴、生成波形は
  ログ・履歴・Git に残さない (`.gitignore` で `*.wav` やトークンファイルなどを除外している)。
- 設定 (`%APPDATA%\VoiceCall\config.json`) に保存するのは、機器名、音量、相槌の定型文、接続方式だけ。例は `config.example.json`。
- トークンは `Authorization` ヘッダーだけで送る。URL・コマンドライン引数・ログには載せない。
- プロファイルを解除したときと切断したときは参照を捨てる。遅れて完了した登録結果も無効にする。

## 11. 確認済みのバージョン

| 対象 | バージョン | 確認範囲 |
|---|---|---|
| Python | 3.12.10 (Windows 11) | 全試験 |
| PySide6 / sounddevice / numpy | 6.12.1 / 0.5.6 / 2.5.5 | 全試験、実機での機器列挙 (PortAudio: MME / DirectSound / WASAPI / WDM-KS) |
| FastAPI / uvicorn / websockets / scipy / pydantic | 0.168.3 / 0.58.0 / 17.4 / 1.18.1 / 2.14.4 | 全試験 |
| qwen-tts | 0.1.1 | WSL2 + ROCm で声の登録と合成を確認 (Windows ネイティブと CUDA は未確認) |
| transformers / accelerate | 4.57.3 / 1.12.0 (qwen-tts の固定に従う) | 依存関係の解決だけ |
| numpy / scipy (ROCm 用の固定) | 1.26.4 / 1.17.1 | fake を使った試験 (Windows。GPU は未確認) |
| torch (ROCm) | 2.9.1+rocm7.2.1 (torchaudio 2.9.0、triton 3.5.1) | WSL2 + RX 9070 XT で推論とベンチマークまで確認 |
| ROCm / librocdxg | 7.2.1 / 1.2.2 (Ubuntu 24.04.5、WSL カーネル 6.18) | `rocminfo` で gfx1201 を認識 |
| モデル | Qwen/Qwen3-TTS-12Hz-0.6B-Base | revision `5d83992436eae1d760afd27aff78a71d676296fc` で確認 |

## トラブルシューティング

- **`PortAudio library not found` / `error 0xce`**: 仮想環境のパスが長すぎる。短いパスに作り直す。
- **「接続を拒否されました (HTTP 403)」**: トークンが一致していないか、すでに別のクライアントが接続している。
  8765 番ポートで古いサーバーが動いていないか確認する: `Get-NetTCPConnection -LocalPort 8765 -State Listen`
- **「サーバーが終了しました」**: `%APPDATA%\VoiceCall\server.log` を確認する (ポート使用中、依存関係の不足など)。
- **語頭が欠ける**: Discord の自動入力感度とノイズ抑制を 1 つずつ見直す (§2)。
