# Manufacturing Insight

**— ものづくり白書を活用した出典付きAIナレッジ検索システム —**

大規模なPDF資料（日本語・スキャンPDF含む）を読み込み、質問に対して**資料内の根拠に基づいて**回答する RAG 型チャットボットです。

- 回答には根拠にした資料の番号（`[資料1]` など）が付き、クリックすると該当ページの本文を確認できます
- 資料に書かれていないことは推測で答えず、「資料内に該当情報がありません。」と答えます
- 文字のないスキャンページも、Gemini で文字を読み取って（OCR）検索対象にします

## 提出物とデモ

| 提出物 | 場所 |
|---|---|
| デモアプリ（公開中） | **https://manufacturing-rag-chatbot-679648895098.asia-northeast1.run.app** |
| 実装コード | このリポジトリ（取り込み `ingest.py` → 検索・回答 `src/` → 画面 `app.py`） |
| レポート（スライド）・Phase 2 提案書・利用者向け手順書 | 別途 ZIP（PDF）で提出 |

- デモアプリは、使われていないときは自動で停止しています。最初に開いたときや最初の質問は、起動のため少し時間がかかることがあります
- 料金対策のため、質問は全員の合計で1日200回までにしています（日本時間の0時にリセット）
- 手元で動かす手順は、下の「[セットアップ](#セットアップwindows)」と「[Docker で起動する](#docker-で起動する)」を見てください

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
        Q --> K[キーワード検索<br>BM25]
        E2 --> V[意味の近さで検索<br>ベクトル]
        F -.-> V
        F -.-> K
        V --> S[2つの順位を合わせる<br>ハイブリッド RRF]
        K --> S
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
- グラフのあるページは Gemini で読み取って文章にし、本文とは別のチャンクとして追加します。結果は `data/figure_cache/` に保存され、途中で止まっても続きから再開できます。先に読み取りだけ済ませたいときは `python -m src.figure_reader --all`
- グラフの読み取りには `.env` の `FIGURE_MODEL`（未設定なら `GEMINI_MODEL`）を使います。無料枠では1日の回数制限（3.5-flash は1日20回）に達することがあります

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
| サイドバー「参考にする資料の数」 | 1回の質問で検索する資料の数（既定は8件） |
| 🔎 資料の言葉に言い換えて検索しました | 質問と資料の関連度が低めだったので、AIが質問を資料の言葉に言い換えて、元の質問と合わせて検索し直したことを表します |
| 「資料内に該当情報がありません。」＋案内文 | 資料と関係の深い内容が見つからなかったため、AIに回答を作らせずに案内だけを出しています（作り話の防止） |

### ターミナルで試す（画面なし）

```powershell
python -m src.rag "製造業の人手不足の状況は？"
```

### Docker で起動する

Python の環境を作らなくても、[Docker Desktop](https://www.docker.com/products/docker-desktop/) があれば同じ画面を起動できます。

```powershell
docker compose up --build    # イメージを作って起動（初回は10分ほど）
# → http://localhost:8501 を開く。止めるときは Ctrl + C（または docker compose down）
```

- **先に `python ingest.py` で取り込みを済ませておく必要があります**。イメージには取り込み済みの `data/chroma_db/` をそのまま入れます（コンテナの中で取り込むと、Embedding に十数分・OCR やグラフ読み取りに API 料金がかかるため）
- APIキーはイメージに入れず、起動するときに `.env` の内容を環境変数として渡します（`compose.yaml` の `env_file`）
- Embedding モデルはビルドのときに取得してイメージに入れてあるので、起動のたびにダウンロードはしません
- イメージの大きさは約3.8GB（PyTorch CPU版 約1GB・ライブラリ 約1.4GB・Embedding モデル 約1.3GB）

### クラウドに公開する（Google Cloud Run）

公開デモは Google Cloud Run（東京リージョン）で動かしています。使われていないときは自動で0台になり、料金がかかりません（次に開いたときは起動まで少し待ちます）。

```powershell
# 1. クラウド上でイメージを作る（.gcloudignore に書いたファイル＝.env などは送らない）
gcloud builds submit --region=asia-northeast1 --tag asia-northeast1-docker.pkg.dev/<プロジェクトID>/rag/app:v1 --timeout=3600s .

# 2. 公開する（APIキーは Secret Manager の gemini-api-key から渡す）
gcloud run deploy manufacturing-rag-chatbot --image asia-northeast1-docker.pkg.dev/<プロジェクトID>/rag/app:v1 `
  --region asia-northeast1 --port 8501 --cpu 2 --memory 4Gi --min-instances 0 --max-instances 1 `
  --concurrency 20 --session-affinity --timeout 3600 --cpu-boost --allow-unauthenticated `
  --set-env-vars GEMINI_MODEL=gemini-3.5-flash-lite,DAILY_QUESTION_LIMIT=200 `
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

- 最初の1回だけ、Cloud Run・Artifact Registry・Cloud Build・Secret Manager を有効にし、イメージの置き場（`gcloud artifacts repositories create rag --repository-format=docker --location=asia-northeast1`）と、APIキーのシークレット `gemini-api-key` を作っておきます
- `--max-instances 1`：同時に動くのは1台まで（料金の上限を抑え、質問回数の上限も正しく数えるため）
- `--session-affinity`：Streamlit は画面とサーバーがつながったまま動くので、同じ人は同じサーバーにつなぐ
- 資料を更新したときは、手元で `python ingest.py` → タグを `v2` などに変えて 1・2 をやり直します

## 設定

`.env` で変更できる項目です（`.env.example` に説明があります）。

| 項目 | 内容 | 既定値 |
|---|---|---|
| `GEMINI_API_KEY` | Gemini の APIキー（必須） | — |
| `GEMINI_MODEL` | 回答とOCRに使う Gemini のモデル | `gemini-3.5-flash` |
| `FIGURE_MODEL` | グラフの読み取りに使う Gemini のモデル（精度重視） | `GEMINI_MODEL` と同じ |
| `SEARCH_MODE` | 検索方式：`hybrid`（両方）／`vector`（意味の近さ）／`bm25`（キーワード） | `hybrid` |
| `DAILY_QUESTION_LIMIT` | 画面から質問できる1日の回数（全員の合計、日本時間0時にリセット）。ネットに公開するときの料金対策。上限に達すると Gemini を呼ばずに案内を出す。アプリを再起動すると数え直し | `0`（無制限） |

チャンクの大きさ、検索する件数、Gemini の待ち時間の上限などは [src/config.py](src/config.py) にまとめてあります。

## テスト（検索の精度の確認）

```powershell
python -m tests.evaluate_search
```

質問ごとに、答えが載っているページが検索結果の上位8件（`TOP_K`）に入るかを、3つの検索方式（vector / bm25 / hybrid）で比べます（Gemini は使いません）。
質問は30問です：言い換え型の文章15問（[questions.json](tests/questions.json)）、グラフ5問（[figure_questions.json](tests/figure_questions.json)）、施策名・略語などのキーワード型10問（[keyword_questions.json](tests/keyword_questions.json)）。

最新の結果（2026-12-02）：

| 方式 | 1位が正解 | 上位8件に正解 | 順位スコア | 文章 | グラフ | キーワード |
|---|---|---|---|---|---|---|
| vector | 25/30 | 28/30 | 0.88 | 0.89 | 1.00 | 0.80 |
| bm25 | 22/30 | 30/30 | 0.83 | 0.73 | 1.00 | 0.90 |
| **hybrid（採用）** | 24/30 | **30/30** | 0.88 | 0.86 | 1.00 | 0.85 |

（右3列は質問の種類ごとの順位スコア。1位=1点、2位=0.5点…の平均）
ベクトル検索は「Go-Tech事業」「マナビDX」のような資料に特有の名前を見落とし、BM25 は言い換えに弱いという結果でした。
ハイブリッドは言い換え型でもキーワード型でも大きく崩れないため、採用しています。

### 関連度が低いときの制御の確認

```powershell
python -m tests.evaluate_low_score
```

検索1位の関連度スコアで、次のように動きを変えています（値は [src/config.py](src/config.py)）。

| 1位の関連度 | 動き |
|---|---|
| 0.86 以上 | そのまま回答 |
| 0.83〜0.86 | AIが質問を資料の言葉に言い換えて検索し、元の質問の結果と合わせる（リフレーミング） |
| 0.83 未満（言い換え後も） | AIに回答を作らせず、案内を返す |

しきい値は実測で決めました：答えがある質問は 0.842 以上、明らかに無関係な質問（天気・飲食店・プログラミング・社内規程など）は 0.826 以下。
くだけた言い方の質問8問・無関係な質問10問（[tests/low_score_questions.json](tests/low_score_questions.json)）の結果：

| | くだけた質問：正解 | 誤って断った | 無関係な質問：断った（うちAIを使わず） |
|---|---|---|---|
| 言い換えなし | 7/8 | 0 | 10/10（10） |
| 言い換えあり | 7/8 | 0 | 10/10（10） |

言い換えで検索結果を**置き換える**方式では、言い換えが広すぎて正解ページを失い、誤って断る質問が1問出ました。そのため元の質問の結果と**合わせる**方式にしています。
このテストでは言い換えの効果（正解の増加）は確認できず、害もありませんでした。不正解の1問（「2023年って企業は設備にどれくらいお金使った？」）は、質問があいまいで、全産業ではなく製造業の設備投資の数値を答えたものです。

### 回答の正確さの確認

```powershell
python -m tests.evaluate_answers
```

想定回答つきの20問（[tests/answer_questions.json](tests/answer_questions.json)。文章7・グラフ2・施策6・資料に答えが無い質問5）で実際に回答を作り、
キーワード判定と、別のモデル（`JUDGE_MODEL`、既定 gemini-3.5-flash）による採点の2通りで確かめます。結果は `tests/results/` に保存されます。

最新の結果（2026-12-02、回答は gemini-3.5-flash-lite。関連度の制御を入れた後も同じ結果）：

| 検索方式 | 正解（答えがある15問） | 取りこぼし | 正しく断った（答えが無い5問） | ハルシネーション（幻覚：資料に無いことを書いた） |
|---|---|---|---|---|
| **hybrid・資料8件（採用）** | **15/15** | 0 | 5/5 | **0/20** |
| hybrid・資料5件 | 14/15 | 1 | 5/5 | 0/20 |
| vector・資料5件 | 13/15 | 2 | 5/5 | 0/20 |

誤った数値を答えたケースは無く、失敗は「答えがあるのに該当情報なしと答えた（取りこぼし）」だけでした。
AIに渡す資料を5件→8件に増やすと取りこぼしが無くなり、資料外の質問でも作り話は増えなかったため、8件を既定にしています。

### 独立テスト（資料を見ていないAIが作った質問）

上の質問は、開発者側（Claude）が資料を見ながら作ったため、答えやすい聞き方に偏っている可能性があります。
そこで、資料の本文を見ていない ChatGPT に、目次と使う場面（経営企画部）だけを伝えて20問を作ってもらいました
（依頼文：[tests/blind_test_prompt.md](tests/blind_test_prompt.md)、原文：[tests/blind_questions_raw.json](tests/blind_questions_raw.json)）。
正解は資料で調べて根拠ページ付きでまとめ（[tests/blind_questions.json](tests/blind_questions.json)。3問を人が PDF で抜き取り確認）、
採点基準を決めてから**1回だけ**実行しました（結果を見てからの調整はしていません）。

```powershell
python -m tests.evaluate_answers tests\blind_questions.json
```

| 種類 | AI採点 | 人の確認後 |
|---|---|---|
| 固有名詞・専門用語（3問） | 正解 3 | 同じ |
| 数値・年齢・割合（3問） | 正解 2・取りこぼし 1 | 正解 1・一部正解 1・取りこぼし 1 |
| 言い換え・類義語（4問） | 正解 4 | 同じ |
| 複数情報の組み合わせ（4問） | 正解 3・一部正解 1 | 同じ |
| 曖昧な質問（3問） | 正解 2・取りこぼし 1 | 同じ |
| 資料外（3問） | 正しく断った 3 | 同じ |
| **資料に無いことを書いた回答（ハルシネーション）** | **0/20** | 0/20 |

答えがある17問の正解は 14/17（人の確認後 13/17）で、自作の質問（15/15）より下がりました。自作の質問が答えやすかったことを示しています。

わかったこと：
- **作り話はしない一方、慎重すぎる**：失敗の多くは、関連する資料を渡されているのに「該当情報なし」と答えたもの
  （例：「能力開発に取り組む企業は何割？」に対し、資料は「OJTを実施した事業所の割合」と言葉が違うため断った）
- **数値の集計期間の取り違え**：「製造業の設備投資額は？」に、グラフの四半期の値（約4.7兆円）を年額のように答えた。
  グラフを文章化したチャンクに「四半期」の注記が無かったのが原因。**AI採点はこれを見逃した**ため、人による抜き取り確認が必要

グラフにしか答えが無い質問（[tests/figure_questions.json](tests/figure_questions.json)・5問）で、回答が正しいかも確かめられます。

```powershell
python -m tests.evaluate_figures
```

結果：グラフの読み取りなし **1/5**（うち2問は誤った数値を回答）→ 読み取りあり **5/5**

## わかっている制限

- **グラフの読み取りはAIによるもの**：グラフのあるページ（112ページ）は、取り込み時に Gemini が画像から読み取って文章にしています。数値ラベルの位置（座標）も渡して取り違えを防いでいますが、目盛りから読んだ「約」付きの値は目安です。画面では「AIがグラフから読み取った内容（数値は目安）」と表示します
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
| 入力した質問が別の言葉で表示される（例: 技能五輪 → スキル五輪） | ブラウザの自動翻訳が効いています。アドレスバーの翻訳アイコンから「原文を表示」を選んでください。Docker 版は「日本語のページ・翻訳しない」という目印を入れてあるので起きません |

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
│   ├── figure_reader.py # グラフを Gemini で読み取って文章化
│   ├── chunker.py       # 文章をチャンクに分割
│   ├── embedder.py      # 文章をベクトルに変換
│   ├── vector_store.py  # ChromaDB への保存と検索（ベクトル検索）
│   ├── bm25.py          # キーワード検索 BM25（自作。日本語は2文字ずつ区切る）
│   ├── retriever.py     # 検索の入口（vector / bm25 / hybrid を切り替え）
│   ├── llm.py           # Gemini API の呼び出し（再試行・待ち時間の上限）
│   └── rag.py           # 検索→回答生成（全体の司令塔）
├── tests/
│   ├── questions.json   # 検索テスト用の質問と正解ページ
│   ├── keyword_questions.json # 施策名・略語などで探す質問
│   ├── evaluate_search.py     # 3つの検索方式を比べる
│   ├── answer_questions.json  # 想定回答つきの質問（回答テスト用）
│   ├── blind_*            # 独立テスト（ChatGPTが作った質問・依頼文・正解）
│   ├── evaluate_answers.py    # 回答の正確さ・ハルシネーションを採点
│   ├── results/               # 回答テストの結果
│   ├── low_score_questions.json # くだけた質問・無関係な質問
│   ├── evaluate_low_score.py  # 関連度が低いときの制御を確認
│   ├── figure_questions.json # グラフにしか答えが無い質問
│   └── evaluate_figures.py
├── data/                # （GitHubには上げない）
│   ├── pdfs/            # 取り込むPDFを置く
│   ├── chroma_db/       # ベクトルDB（自動生成）
│   ├── ocr_cache/       # OCR結果の保存（自動生成）
│   └── figure_cache/    # グラフの読み取り結果の保存（自動生成）
├── docs/design.md       # 設計書
├── Dockerfile           # Docker イメージの作り方
├── compose.yaml         # Docker で起動するための設定
├── .dockerignore        # Docker イメージに入れないファイル（.env など）
├── .gcloudignore       # Google Cloud に送らないファイル（中身は .dockerignore と同じ）
├── requirements.txt     # 必要なライブラリ（バージョン固定）
├── .env.example         # 設定のひな形
└── .gitignore           # GitHubに上げないファイルの指定
```

## セキュリティ

- APIキーは `.env` にだけ書きます。`.env` は `.gitignore` に入っているので GitHub には上がりません
- PDF・ベクトルDB・OCR結果も社内情報を含む可能性があるため、GitHub には上げません
