# Manufacturing Knowledge Assistant

大規模なPDF資料（日本語・スキャンPDF含む）を読み込み、質問に対して**資料内の根拠に基づいて**回答する RAG 型チャットボットです。

- 回答には根拠にした資料の番号（`[資料1]` など）が付き、クリックすると該当ページの本文を確認できます
- 資料に書かれていないことは推測で答えず、「資料内に該当情報がありません。」と答えます
- 文字のないスキャンページも、Gemini で文字を読み取って（OCR）検索対象にします

> 設計の詳細（仕組み・ファイルの役割・開発手順）は [docs/design.md](docs/design.md) を見てください。

## 仕組み

```mermaid
flowchart LR
    subgraph 取り込み["① 取り込み（PDFを追加したときだけ）ingest.py"]
        A[PDF] --> B[読み込み<br>PyMuPDF]
        B -->|スキャンページ| C[OCR<br>Gemini]
        B --> D[チャンク分割]
        C --> D
        D --> E[Embedding<br>ruri-v3]
        E --> F[(ベクトルDB<br>ChromaDB)]
    end
    subgraph 回答["② 回答（質問のたび）app.py"]
        Q[質問] --> E2[Embedding]
        E2 --> S[似ている資料を検索]
        F -.-> S
        S --> L[Gemini が<br>資料だけを根拠に回答]
        L --> UI[回答＋参考資料を表示]
    end
```

重い処理（PDF読み込み・OCR・Embedding）は①で一度だけ行って保存しておくので、質問のたびにPDFを読み直す必要はありません。

## 技術スタック

| 役割 | 技術 |
|---|---|
| PDF読み込み | PyMuPDF |
| OCR・回答生成 | Gemini API（`google-genai`） |
| チャンキング | Python 独自実装 |
| Embedding | Sentence Transformers（`cl-nagoya/ruri-v3-310m`・日本語特化） |
| ベクトルDB | ChromaDB |
| UI | Streamlit |

## セットアップ（Windows）

```powershell
# 1. 仮想環境を作成して有効化
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. ライブラリをインストール
pip install -r requirements.txt

# 3. APIキーを設定（.env を作成して GEMINI_API_KEY を書き込む）
copy .env.example .env

# 4. 環境チェック（全部 [OK] になればよい）
python check_env.py
```

- APIキーは [Google AI Studio](https://aistudio.google.com/apikey) で取得できます
- Embedding モデル（数百MB）は、初めて使うときに自動でダウンロードされます

> **注意（Windows 11）**: 「スマート アプリ コントロール」が有効だと PyTorch や ChromaDB の DLL がブロックされ、
> `アプリケーション制御ポリシーによってこのファイルがブロックされました` というエラーになります。
> その場合はスマート アプリ コントロールをオフにしてください。

## 使い方

以下のコマンドは、仮想環境を有効化した状態（`.venv\Scripts\Activate.ps1` の後）で実行します。

### 1. PDFを取り込む

`data/pdfs/` にPDFを置いて、次を実行します。

```powershell
python ingest.py           # 新しいPDF・中身が変わったPDFだけ取り込む
python ingest.py --force   # 全部取り込み直す（チャンク分割の設定を変えたときなど）
```

- 前回から変わっていないPDFは自動でスキップします。`data/pdfs/` から消したPDFは、データベースからも消えます
- 時間の目安：340ページのPDFで約13分（GPUなしのノートPC。ほとんどが Embedding の時間）
- OCR の結果は `data/ocr_cache/` に保存され、2回目以降は再利用します（APIの節約）

### 2. チャット画面を起動する

```powershell
streamlit run app.py
```

ブラウザが自動で開きます（開かなければ http://localhost:8501 を開く）。終了するときはターミナルで `Ctrl + C` を押します。

### 画面の見方

| 表示 | 意味 |
|---|---|
| `[資料1]` | 回答の根拠にした資料の番号。**クリックすると**、下の「参考にした資料」の該当する資料が開きます |
| 回答で引用 | その資料が、実際に回答の中で使われたことを表します |
| 関連度スコア：0.88 | 質問と検索された文章の意味的な近さを示す指標です。回答の正確性を示すものではありません |
| 📊 グラフ・表の数値 ○行を省略 | グラフの目盛りなど、数値だけの行の羅列をまとめたものです。クリックすると元のデータを表示します |
| サイドバー「参考にする資料の数」 | 1回の質問で検索する資料の数（既定は5件） |

### ターミナルで試す（画面なし）

```powershell
python -m src.rag "製造業の人手不足の状況は？"
```

## 設定

`.env` で変更できる項目です（`.env.example` に説明があります）。

| 項目 | 内容 | 既定値 |
|---|---|---|
| `GEMINI_API_KEY` | Gemini の APIキー（必須） | — |
| `GEMINI_MODEL` | 回答とOCRに使う Gemini のモデル | `gemini-3.5-flash` |

チャンクの大きさ、検索する件数、Gemini の待ち時間の上限などは [src/config.py](src/config.py) にまとめてあります。

## テスト（検索の精度の確認）

```powershell
python -m tests.evaluate_search
```

[tests/questions.json](tests/questions.json) の質問ごとに、答えが載っているページが検索結果の上位5件に入るかを調べます。
チャンク分割や Embedding の設定を変えたとき、良くなったか悪くなったかを比べるために使います。

最新の結果（2026-12-01）：**正解率 15/15 = 100%、順位スコア 0.97**

## わかっている制限

- **グラフの中の数値には答えにくい**：PDFのグラフは、棒や線が「絵」なので、数値の読み取りができません。本文に書かれている内容には答えられます（改善予定：グラフを Gemini で読み取って文章にする）
- **会話は1問ずつ独立**：前の質問を踏まえた「それって具体的には？」のような続きの質問には対応していません
- **PDFの追加はコマンドで行う**：画面からPDFをアップロードする機能はまだありません

## 困ったとき

| 症状 | 原因と対処 |
|---|---|
| 回答が返ってこない／「…秒以内に返事がありませんでした」と出る | Gemini が混み合っています。少し時間をおくか、`.env` に `GEMINI_MODEL=gemini-3.5-flash-lite`（軽量版）を書いて画面を起動し直してください |
| 「Gemini APIでエラーが発生しました（503）」 | 同上（混雑）。自動で数回再試行したうえで表示しています |
| 「GEMINI_API_KEY が設定されていません」 | `.env` を作ってAPIキーを書き込んでください（セットアップの手順3） |
| 画面に「ベクトルDBが空です」と出る | 先に `python ingest.py` でPDFを取り込んでください |
| `アプリケーション制御ポリシーによって…ブロックされました` | Windows 11 のスマート アプリ コントロールをオフにしてください |

## フォルダ構成

```
manufacturing-rag-chatbot/
├── app.py               # チャット画面（Streamlit）
├── ingest.py            # PDFを取り込んでベクトルDBに保存する
├── check_env.py         # 環境チェック
├── src/
│   ├── config.py        # 設定値をまとめた場所
│   ├── pdf_loader.py    # PDFをページごとに読み込む（章・節の見出しも取り出す）
│   ├── ocr.py           # スキャンページを Gemini で文字起こし
│   ├── chunker.py       # 文章をチャンクに分割
│   ├── embedder.py      # 文章をベクトルに変換
│   ├── vector_store.py  # ChromaDB への保存と検索
│   ├── llm.py           # Gemini API の呼び出し（再試行・待ち時間の上限）
│   └── rag.py           # 検索→回答生成（全体の司令塔）
├── tests/
│   ├── questions.json   # 検索テスト用の質問と正解ページ
│   └── evaluate_search.py
├── data/                # （GitHubには上げない）
│   ├── pdfs/            # 取り込むPDFを置く
│   ├── chroma_db/       # ベクトルDB（自動生成）
│   └── ocr_cache/       # OCR結果の保存（自動生成）
├── docs/design.md       # 設計書
├── requirements.txt     # 必要なライブラリ（バージョン固定）
├── .env.example         # 設定のひな形
└── .gitignore           # GitHubに上げないファイルの指定
```

## セキュリティ

- APIキーは `.env` にだけ書きます。`.env` は `.gitignore` に入っているので GitHub には上がりません
- PDF・ベクトルDB・OCR結果も社内情報を含む可能性があるため、GitHub には上げません
