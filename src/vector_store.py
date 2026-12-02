"""
ベクトルDB（ChromaDB）への保存と検索を行うファイル（Step 5）。

- 保存: チャンクの本文・ベクトル・情報（ファイル名・ページ番号・見出し）をまとめて保存する
- 検索: 質問のベクトルと「向き」が近いチャンクを、近い順に取り出す

データは data/chroma_db/ にファイルとして保存されるので、
一度取り込めば、次回からは取り込み直さなくても検索できます。

動作確認:
    .venv\\Scripts\\python.exe -m src.vector_store                    # 決まった質問で検索
    .venv\\Scripts\\python.exe -m src.vector_store "知りたいこと"     # 自分の質問で検索
"""
import sys
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

from src import config
from src.chunker import Chunk


@dataclass
class SearchResult:
    """検索結果1件分"""

    text: str          # チャンクの本文
    source: str        # ファイル名
    page_number: int   # ページ番号
    heading: str       # 章・節の見出し
    figure: str        # 図表タイトル（図表の途中のチャンクのみ）
    score: float       # 質問との似ている度（1に近いほど似ている）
    kind: str = "text" # 種類: "text" = PDFの本文 / "figure" = AIがグラフを読み取ったもの
    chunk_id: str = "" # チャンクのID（ハイブリッド検索で、同じチャンクかどうかを見分けるのに使う）


def _to_result(chunk_id: str, text: str, meta: dict, score: float) -> SearchResult:
    """ChromaDBから取り出した1件を SearchResult にする"""
    return SearchResult(
        text=text,
        source=meta["source"],
        page_number=meta["page_number"],
        heading=meta.get("heading", ""),
        figure=meta.get("figure", ""),
        score=score,
        kind=meta.get("kind", "text"),  # 古いデータには無いので、無ければ本文扱い
        chunk_id=chunk_id,
    )


def get_collection():
    """ChromaDBの「コレクション（保存場所）」を開く。無ければ作る。"""
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),  # 利用状況をChromaDB社に送らない
    )
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},  # 「向き」の近さ（コサイン類似度）で比べる
        embedding_function=None,  # ベクトルは自分で作る（embedder.py）ので、ChromaDB側では作らない
    )


def count() -> int:
    """保存されているチャンクの数"""
    return get_collection().count()


def delete_source(source: str) -> None:
    """指定したファイルのチャンクを全部消す（PDFを取り込み直すときに使う）"""
    get_collection().delete(where={"source": source})


def source_hashes() -> dict[str, str]:
    """保存済みのファイルごとの「中身のID（ハッシュ値）」を返す。例: {"document.pdf": "1a2b3c4d5e6f"}
    取り込み時に、PDFの中身が変わったかどうかを調べるのに使う。"""
    metadatas = get_collection().get(include=["metadatas"])["metadatas"]
    return {m["source"]: m.get("file_hash", "") for m in metadatas}


def add_chunks(chunks: list[Chunk], embeddings: list[list[float]], file_hash: str = "") -> None:
    """チャンクとベクトルを保存する。同じIDがすでにあれば上書きする。
    file_hash には元のPDFの中身のID（ハッシュ値）を渡す（変更の有無を調べるため）。"""
    collection = get_collection()
    batch = 1000  # 一度に保存する数（多すぎるとChromaDBがエラーになるため分ける）
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        collection.upsert(  # upsert = 無ければ追加、あれば上書き
            ids=[c.chunk_id for c in part],
            embeddings=embeddings[i:i + batch],
            documents=[c.text for c in part],
            metadatas=[
                {
                    "source": c.source,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "heading": c.heading,
                    "figure": c.figure,
                    "kind": c.kind,
                    "file_hash": file_hash,
                }
                for c in part
            ],
        )


def search(query_embedding: list[float], top_k: int = config.TOP_K) -> list[SearchResult]:
    """質問のベクトルに近いチャンクを top_k 件、近い順に返す"""
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    # 結果は「質問ごとのリスト」で返ってくる。質問は1つなので [0] を取り出す
    # ChromaDBは「距離」で返すので、1 - 距離 で「似ている度」に直す
    return [
        _to_result(chunk_id, text, meta, 1 - distance)
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def get_all() -> tuple[list[str], list[str], list[dict]]:
    """保存されている全チャンクの (ID, 本文, 情報) を返す（BM25の索引づくりに使う）"""
    data = get_collection().get(include=["documents", "metadatas"])
    return data["ids"], data["documents"], data["metadatas"]


def get_by_ids(ids: list[str], query_embedding: list[float]) -> list[SearchResult]:
    """指定したIDのチャンクを、質問との「似ている度」を付けて、ids の順番で返す。
    BM25で見つけたチャンクにも、ベクトル検索と同じ基準の点数を付けるために使う。"""
    if not ids:
        return []
    data = get_collection().get(ids=ids, include=["documents", "metadatas", "embeddings"])
    found = {}
    for chunk_id, text, meta, emb in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"]):
        # ベクトルは長さ1にそろえてあるので、掛け合わせて足すだけで「似ている度」になる
        similarity = float(sum(a * b for a, b in zip(emb, query_embedding)))
        found[chunk_id] = _to_result(chunk_id, text, meta, similarity)
    return [found[i] for i in ids if i in found]


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    import time

    from src.embedder import embed_query

    if count() == 0:
        print("ベクトルDBが空です。先に ingest.py を実行してください。")
        print("    .venv\\Scripts\\python.exe ingest.py")
        sys.exit(1)

    print(f"■ 保存されているチャンク数: {count()}\n")

    questions = sys.argv[1:] or [
        "直近3年間で最も事業に影響した企業行動は何か",
        "製造業の人手不足の状況は",
        "DXを進める上での課題",
    ]
    for q in questions:
        start = time.time()
        results = search(embed_query(q))
        print(f"質問: {q}（検索 {time.time() - start:.2f}秒）")
        for r in results:
            preview = r.text.replace("\n", " ")[:50]
            print(f"  {r.score:.3f} p.{r.page_number:<4} {preview}")
        print()
