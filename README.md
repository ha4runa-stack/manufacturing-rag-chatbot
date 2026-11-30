# Manufacturing Knowledge Assistant

大規模なPDF資料（日本語・スキャンPDF含む）を読み込み、質問に対して資料内の根拠に基づいて回答する RAG 型チャットボットです。

## 技術スタック

| 役割 | 技術 |
|---|---|
| PDF読み込み | PyMuPDF |
| チャンキング | Python 独自実装 |
| Embedding | Sentence Transformers |
| ベクトルDB | ChromaDB |
| LLM | Gemini API |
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

# 4. 環境チェック
python check_env.py
```

> **注意（Windows 11）**: 「スマート アプリ コントロール」が有効だと PyTorch や ChromaDB の DLL がブロックされ、
> `アプリケーション制御ポリシーによってこのファイルがブロックされました` というエラーになります。

## フォルダ構成

```
manufacturing-rag-chatbot/
├── data/
│   ├── pdfs/        # 読み込ませたいPDFを置く（GitHubには上げない）
│   └── chroma_db/   # ベクトルDBの保存先（自動生成）
├── docs/design.md   # 設計書（全体の仕組み・開発手順）
├── src/             # 各機能のモジュール
├── check_env.py     # 環境チェック用スクリプト
├── requirements.txt # 必要ライブラリ一覧
├── .env.example     # APIキー設定のひな形
└── .gitignore       # GitHubに上げないファイルの指定
```
