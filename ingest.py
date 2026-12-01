"""
PDFを取り込んでベクトルDBに保存するスクリプト（Step 6）。

data/pdfs/ にあるPDFを1つずつ、次の順番で処理します:
    PDF読み込み → OCR（スキャンページだけ） → チャンク分割
    → グラフの読み取り（グラフのあるページだけ・Gemini） → ベクトル化 → ベクトルDBに保存

ベクトル化はCPUだと時間がかかる（340ページで約13分）ので、
  - 前回から中身が変わっていないPDF → スキップ
  - 中身が変わったPDF               → 古いデータを消して取り込み直す
  - data/pdfs/ から消えたPDF         → ベクトルDBからも消す
という動きにしています。

使い方:
    .venv\\Scripts\\python.exe ingest.py           # 新しい・変わったPDFだけ取り込む
    .venv\\Scripts\\python.exe ingest.py --force   # 全部取り込み直す（チャンク分割の設定を変えたとき等）
"""
import sys
import time

from src import config
from src.chunker import chunk_pages
from src.embedder import embed_documents
from src.figure_reader import figure_chunks
from src.ocr import apply_ocr, file_hash_of
from src.pdf_loader import list_pdfs, load_pdf
from src.vector_store import add_chunks, count, delete_source, source_hashes


def main(force: bool = False) -> None:
    pdfs = list_pdfs()
    if not pdfs:
        print(f"PDFが見つかりません。{config.PDF_DIR} にPDFを置いてください。")
        sys.exit(1)

    saved = source_hashes()  # ベクトルDBに入っているファイル名と、その中身のID
    print(f"■ PDF {len(pdfs)}件 / ベクトルDBに保存済みのファイル {len(saved)}件\n")

    # 1. data/pdfs/ から消えたPDFのデータを、ベクトルDBからも消す
    pdf_names = {p.name for p in pdfs}
    for source in saved:
        if source not in pdf_names:
            delete_source(source)
            print(f"  削除: {source}（data/pdfs/ に無いため）")

    # 2. PDFを1つずつ取り込む
    total_start = time.time()
    for pdf in pdfs:
        file_hash = file_hash_of(pdf)
        if not force and saved.get(pdf.name) == file_hash:
            print(f"  スキップ: {pdf.name}（前回から変更なし）")
            continue

        print(f"■ 取り込み: {pdf.name}")
        start = time.time()
        pages = apply_ocr(pdf, load_pdf(pdf))
        chunks = chunk_pages(pages)
        figures = figure_chunks(pdf, pages)  # AIがグラフを読み取ったチャンク（本文とは別に追加）
        chunks += figures
        print(f"  {len(pages)}ページ → {len(chunks)}チャンク（うちグラフの読み取り {len(figures)}）。ベクトルに変換中…")
        vectors = embed_documents([c.text_for_embedding for c in chunks])

        # 古いデータを消してから保存する（ページ数が減った場合に古いチャンクが残らないように）
        delete_source(pdf.name)
        add_chunks(chunks, vectors, file_hash=file_hash)
        print(f"  完了（{time.time() - start:.0f}秒）\n")

    print(f"\n■ 終了（合計 {time.time() - total_start:.0f}秒）。ベクトルDBのチャンク数: {count()}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
