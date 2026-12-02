"""
設定値を一か所にまとめるファイル（Step 1）。

他のファイルからは次のように使います:
    from src import config
    print(config.CHUNK_SIZE)

ここの数字を変えるだけで、システム全体の動きを調整できます。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# ============================================================
# フォルダの場所
# ============================================================
# このファイル（src/config.py）の2つ上 = プロジェクトのフォルダ
# どこから実行しても同じ場所を指すように、絶対パスで決めておく
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_DIR = PROJECT_ROOT / "data" / "pdfs"            # 取り込むPDFを置く場所
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"    # ベクトルDBの保存先
OCR_CACHE_DIR = PROJECT_ROOT / "data" / "ocr_cache" # OCR結果の保存先（API節約用）
FIGURE_CACHE_DIR = PROJECT_ROOT / "data" / "figure_cache"  # グラフの読み取り結果の保存先（API節約用）

# ============================================================
# APIキー（.env から読み込む。コードには絶対に書かない）
# ============================================================
load_dotenv(PROJECT_ROOT / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ============================================================
# Gemini（回答生成・OCR）
# ============================================================
# .env に GEMINI_MODEL を書けば上書きできる（書かなければ右側の値）
# ※ gemini-2.5-flash は新規ユーザーには提供終了。3.6〜3.8-flash は混雑(503)が多かったため 3.5 を既定に
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# 画面から質問できる回数の上限（全員合わせて1日あたり。日本時間の0時にリセット）。0 なら無制限
# ネットに公開したときに、使われすぎて Gemini の料金がかさむのを防ぐため。手元で使うときは書かなくてよい
DAILY_QUESTION_LIMIT = int(os.getenv("DAILY_QUESTION_LIMIT", "0"))
MAX_RETRIES = 3          # 一時エラー時に再試行する回数
RETRY_WAIT_SECONDS = 5   # 再試行までの待ち時間（秒）
# 1回の問い合わせで返事を待つ上限（秒）。Geminiが混雑して黙ったままのとき、画面が止まり続けないようにする
# ※ OCR（1ページの画像の読み取り）にも使うので、余裕をもった長さにしている
GEMINI_TIMEOUT_SECONDS = 90

# ============================================================
# PDF読み込み・OCR
# ============================================================
# 1ページの文字数がこれ未満なら「スキャンページ」とみなしてOCRする
MIN_TEXT_LENGTH = 20
# グラフの読み取り: 「数値1つだけの行」がこの数以上続くページを「グラフのあるページ」とみなす
FIGURE_MIN_NUMBER_LINES = 4
# グラフの読み取りに使う Gemini のモデル（.env の FIGURE_MODEL で上書き可。空なら GEMINI_MODEL と同じ）
FIGURE_MODEL = os.getenv("FIGURE_MODEL", "")
# 回答の採点（tests/evaluate_answers.py）に使うモデル。回答づくりより性能の高いモデルで採点する
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.5-flash")
OCR_DPI = 200           # ページを画像にするときの解像度（大きいほど鮮明・重い）

# ページの端にある「見出し（章・節）」と「ページ番号」の位置（単位: ポイント。A4は 595×842）
# この範囲の文字は本文から外し、見出しとして別に取り出す
HEADER_TOP_MARGIN = 65   # 上の端: ここより上 → 章の見出し（例: 「第2 章 就業動向と人材確保・育成」）
SIDE_MARGIN = 35         # 右の端: ここより外側 → 節の見出し（縦書き。例: 「第１節 ものづくり人材の…」）
FOOTER_MARGIN = 55       # 下の端: ここより下 → ページ番号（捨てる）

# ============================================================
# チャンク分割
# ============================================================
CHUNK_SIZE = 500         # 1チャンクの目安の文字数
CHUNK_OVERLAP = 100      # 前後のチャンクと重ねる文字数

# ============================================================
# Embedding・検索
# ============================================================
EMBEDDING_MODEL = "cl-nagoya/ruri-v3-310m"  # 日本語特化のEmbeddingモデル
# Ruri v3 は、文章の先頭に「これは質問か、資料か」を表す言葉を付けると精度が上がる作り
EMBEDDING_QUERY_PREFIX = "検索クエリ: "     # 質問に付ける
EMBEDDING_DOCUMENT_PREFIX = "検索文書: "    # 資料（チャンク）に付ける
EMBEDDING_BATCH_SIZE = 16                    # 一度にまとめて変換する数（メモリ不足なら小さく）
COLLECTION_NAME = "manuals"                  # ChromaDB内の保存場所の名前
TOP_K = 8                                    # 質問1回で取り出すチャンク数（5件だと答えのチャンクを取りこぼすことがあったため8件）

# 検索方式: "vector"（意味の近さ）/ "bm25"（キーワード）/ "hybrid"（両方の順位を合わせる）
# .env の SEARCH_MODE で上書き可
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")
# 関連度が低いときの制御（rag.py）。値は「検索1位の関連度スコア」で、実測から決めた（docs/design.md §11）
# 答えがある質問は 0.84 以上、明らかに無関係な質問（天気・飲食店など）は 0.83 未満だった
LOW_SCORE_THRESHOLD = 0.83   # これ未満なら、Gemini に回答を作らせずに「見つからない」と案内する
REFRAME_THRESHOLD = 0.86     # これ未満なら、質問を資料の言葉に言い換えて検索し直す（0 にすると言い換えない）
# 言い換えのときに AI に伝える「どんな資料か」の説明
DOCUMENT_DESCRIPTION = "日本の製造業の動向・統計と国の施策をまとめた政府の報告書（2024年版ものづくり白書）"
BM25_K1 = 1.5           # BM25: 言葉の出現回数をどれだけ重視するか（一般的な値）
BM25_B = 0.75            # BM25: 資料の長さでどれだけ割り引くか（一般的な値）
HYBRID_CANDIDATES = 20   # ハイブリッド: それぞれの検索から何件ずつ候補を集めるか
RRF_K = 60               # ハイブリッド: 順位を点数にするときの調整値（1/(RRF_K+順位)。論文の標準値）


def check_api_key() -> None:
    """APIキーが設定されていなければ、わかりやすいメッセージで停止する"""
    if not GEMINI_API_KEY or GEMINI_API_KEY.startswith("ここに"):
        raise RuntimeError(
            "GEMINI_API_KEY が設定されていません。\n"
            ".env.example をコピーして .env を作り、APIキーを書き込んでください。"
        )


# ------------------------------------------------------------
# 動作確認用: python -m src.config で実行すると設定値を表示する
# ------------------------------------------------------------
if __name__ == "__main__":
    check_api_key()
    print("■ フォルダ")
    print(f"  PDF_DIR       : {PDF_DIR}  (存在: {PDF_DIR.exists()})")
    print(f"  CHROMA_DIR    : {CHROMA_DIR}")
    print(f"  OCR_CACHE_DIR : {OCR_CACHE_DIR}")
    print("■ APIキー")
    # キーそのものは表示しない（画面共有などで漏れないように）
    print(f"  GEMINI_API_KEY: 設定済み（{len(GEMINI_API_KEY)}文字）")
    print("■ パラメータ")
    print(f"  GEMINI_MODEL  : {GEMINI_MODEL}")
    print(f"  CHUNK_SIZE    : {CHUNK_SIZE} / CHUNK_OVERLAP: {CHUNK_OVERLAP}")
    print(f"  EMBEDDING     : {EMBEDDING_MODEL}")
    print(f"  TOP_K         : {TOP_K}")
    print("\n[OK] 設定の読み込みに成功しました")
