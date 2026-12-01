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


def add_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """チャンクとベクトルを保存する。同じIDがすでにあれば上書きする。"""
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
    results = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        results.append(
            SearchResult(
                text=text,
                source=meta["source"],
                page_number=meta["page_number"],
                heading=meta.get("heading", ""),
                figure=meta.get("figure", ""),
                score=1 - distance,  # ChromaDBは「距離」で返すので「似ている度」に直す
            )
        )
    return results


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    import time

    from src.embedder import embed_documents, embed_query

    # DBが空なら、data/pdfs/ の最初のPDFを取り込む（本格的な取り込みは Step 6 の ingest.py で作る）
    if count() == 0:
        from src.chunker import chunk_pages
        from src.ocr import apply_ocr
        from src.pdf_loader import list_pdfs, load_pdf

        pdfs = list_pdfs()
        if not pdfs:
            print(f"PDFが見つかりません。{config.PDF_DIR} にPDFを置いてください。")
            sys.exit(1)
        target = pdfs[0]
        chunks = chunk_pages(apply_ocr(target, load_pdf(target)))
        print(f"■ {target.name}: {len(chunks)}チャンクをベクトルに変換して保存します")
        start = time.time()
        vectors = embed_documents([c.text_for_embedding for c in chunks])
        add_chunks(chunks, vectors)
        print(f"  完了（{time.time() - start:.0f}秒）\n")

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
