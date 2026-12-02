"""
検索の入口（3つの検索方式を切り替えられる）。

    vector : ベクトル検索。質問と「意味」が近いチャンクを探す（言い換えに強い）
    bm25   : キーワード検索。質問と「同じ言葉」を含むチャンクを探す（固有名詞・数字・専門用語に強い）
    hybrid : 両方で候補を集め、それぞれの順位を合わせて並べ直す（RRF: Reciprocal Rank Fusion）

■ RRF（順位を合わせる方法）
  それぞれの検索結果の「順位」を点数 1/(60+順位) に直して足し合わせます。
  ベクトル検索の点数（0〜1）とBM25の点数（上限なし）は単位が違うので、
  点数そのものではなく「順位」だけを使うのがポイントです。
  両方の検索で上位に入ったチャンクほど、最終的に上位になります。

どの方式でも、結果の score には「質問との似ている度（ベクトル）」を入れます。
画面の「関連度スコア」や、関連資料が無いときの判定に同じ基準を使うためです。

動作確認:
    .venv\\Scripts\\python.exe -m src.retriever "技能五輪国際大会に出場できる年齢は？"
"""
import sys

from src import config, vector_store
from src.bm25 import BM25Index
from src.embedder import embed_query
from src.vector_store import SearchResult

MODES = ("vector", "bm25", "hybrid")

# BM25の索引は、作るのに少し時間がかかるので一度作ったら使い回す（チャンク数が変わったら作り直す）
_bm25_cache: dict = {"count": -1, "index": None, "ids": []}


def _bm25() -> tuple[BM25Index, list[str]]:
    """BM25の索引と、索引の順番に並んだチャンクIDを返す"""
    n = vector_store.count()
    if _bm25_cache["count"] != n:
        ids, texts, metas = vector_store.get_all()
        # 見出しや図表タイトルの言葉でも見つかるように、本文の前に付けて索引にする
        docs = [
            "\n".join(filter(None, [m.get("heading", ""), m.get("figure", ""), t]))
            for t, m in zip(texts, metas)
        ]
        _bm25_cache.update(count=n, index=BM25Index(docs), ids=ids)
    return _bm25_cache["index"], _bm25_cache["ids"]


def bm25_ids(question: str, top_k: int) -> list[str]:
    """BM25で見つけたチャンクのIDを、点数の高い順に返す"""
    index, ids = _bm25()
    return [ids[hit.index] for hit in index.search(question, top_k=top_k)]


def rrf(rankings: list[list[str]], top_k: int, k: int = config.RRF_K) -> list[str]:
    """複数の検索結果（IDの順位リスト）を、RRFで1つの順位にまとめる"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:top_k]


def search(question: str, top_k: int = config.TOP_K, mode: str = config.SEARCH_MODE) -> list[SearchResult]:
    """質問に関係するチャンクを top_k 件、関係が深い順に返す"""
    if mode not in MODES:
        raise ValueError(f"SEARCH_MODE は {MODES} のどれかにしてください（今の値: {mode!r}）")

    query_embedding = embed_query(question)
    if mode == "vector":
        return vector_store.search(query_embedding, top_k=top_k)
    if mode == "bm25":
        return vector_store.get_by_ids(bm25_ids(question, top_k), query_embedding)

    # hybrid: 両方から多めに候補を集めて、順位を合わせる
    n = max(config.HYBRID_CANDIDATES, top_k)
    vector_ranking = [r.chunk_id for r in vector_store.search(query_embedding, top_k=n)]
    ids = rrf([vector_ranking, bm25_ids(question, n)], top_k=top_k)
    return vector_store.get_by_ids(ids, query_embedding)


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    import time

    question = " ".join(sys.argv[1:]) or "技能五輪国際大会に出場できる年齢は？"
    print(f"質問: {question}\n")
    for mode in MODES:
        start = time.time()
        results = search(question, mode=mode)
        print(f"■ {mode}（{time.time() - start:.2f}秒）")
        for r in results:
            preview = r.text.replace("\n", " ")[:45]
            print(f"  {r.score:.3f} p.{r.page_number:<4} {r.kind:<6} {preview}")
        print()
