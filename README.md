# AI Companion

日本語と英語の会話を中心にした、Windows向けのローカルAIアプリです。ブラウザ画面で会話し、SQLiteに履歴を保存します。音声認識、読み上げ、VRM表示のコードも含みます。

```text
マイク → SenseVoice → 日本語の重要語を必要に応じて再確認
                            ↓
キーボード ─────────────→ 会話エンジン ← 履歴・記憶
                            ↓
                      ローカルLLM
                            ↓
                   画面・音声・表情
```

## テキスト会話を試す

Windows、Python 3.11〜3.12、uv、Node.js と npm を使用します。モデルと実行ファイルは別途用意してください。

1. llama.cpp のサーバーを依存ファイルと一緒に配置し、`tools/llama.cpp/llama-server.exe` を実行できるようにします。
2. 利用条件を確認した会話モデルの GGUF を `models/llm/nemotron-e4b/` に1つ置きます。モデルの設定やGPU層数は `config/llm.yaml` で変更できます。
3. リポジトリ直下で次を実行します。初回は依存パッケージや埋め込みモデルの取得にネット接続が必要です。

```powershell
uv sync
npm --prefix frontend ci
npm --prefix frontend run build
uv run python -m companion.server --no-voice --open --data-dir data/trial
```

## 音声とキャラクター

[音声認識の設定と辞書](docs/asr_device.md)の手順でSTTモデルを準備します。音声会話には別途、GPU対応のTTS実行環境と、使用許可を得た参照音声 `assets/voice/voice_ref.wav` および対応する原稿 `assets/voice/voice_ref.txt` が必要です。準備後は起動コマンドの `--no-voice` を外します。VRMも利用条件を確認したモデルを用意してください。

## 公開範囲

ソースコードと汎用の設定例を収録しています。モデル重み、音声、VRM、実行バイナリ、会話履歴、個人設定、外部音楽プレーヤー連携は含みません。依存ソフトやモデルの利用条件は各配布元で確認してください。このリポジトリ独自の再利用ライセンスは未設定です。

初期設定では外部APIへの会話の委任は無効です。APIやDiscordの接続情報をソースや設定に書き込まず、必要な場合のみ環境変数を利用してください。ログや会話データは公開しないでください。
