"""
スキャンページをGeminiで文字起こしするファイル（Step 3）。

やること:
  1. スキャンページを画像に変換する（pdf_loader.render_page_image）
  2. 画像をGeminiに送り「書かれている文字を書き起こして」と依頼する
  3. 結果をファイルに保存しておき、2回目以降は保存した結果を使う（API節約）

動作確認:
    .venv\\Scripts\\python.exe -m src.ocr              # data/pdfs/ の最初のPDF
    .venv\\Scripts\\python.exe -m src.ocr <PDFのパス>  # 指定したPDF
"""
import hashlib
import sys
from pathlib import Path

from google.genai import types

from src import config
from src.llm import generate
from src.pdf_loader import Page, list_pdfs, load_pdf, render_page_image

# Geminiへの指示文（プロンプト）
OCR_PROMPT = """この画像はPDF資料の1ページです。画像に書かれている文字をすべて正確に書き起こしてください。

ルール:
- 書かれている文字だけを出力する（説明・感想・前置きは書かない）
- 読む順番は、人間が読む自然な順番（上から下、左から右）にする
- 表はMarkdownの表形式で書く
- 読み取れない文字は推測せず「□」にする
- 文字が1つも無い場合は、何も出力しない
"""


def file_hash_of(pdf_path: Path) -> str:
    """PDFの中身から短いID（ハッシュ値）を作る。
    同じ名前でも中身が変わったPDFなら別のIDになり、古いOCR結果を使わずに済む。"""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):  # 1MBずつ読む
            h.update(block)
    return h.hexdigest()[:12]


def _cache_path(pdf_path: Path, page_number: int, file_hash: str) -> Path:
    """OCR結果の保存場所。例: data/ocr_cache/document_1a2b3c4d5e6f/p0014.txt"""
    return config.OCR_CACHE_DIR / f"{pdf_path.stem}_{file_hash}" / f"p{page_number:04d}.txt"


def apply_ocr(pdf_path: Path, pages: list[Page]) -> list[Page]:
    """pages のうちスキャンページの text をOCR結果で埋める（pages をそのまま書き換えて返す）"""
    pdf_path = Path(pdf_path)
    scanned = [p for p in pages if p.is_scanned]
    if not scanned:
        return pages

    file_hash = file_hash_of(pdf_path)
    for page in scanned:
        cache = _cache_path(pdf_path, page.page_number, file_hash)
        if cache.exists():
            page.text = cache.read_text(encoding="utf-8")
            print(f"  p.{page.page_number}: 保存済みのOCR結果を使用")
            continue

        print(f"  p.{page.page_number}: Geminiで文字起こし中…")
        image = render_page_image(pdf_path, page.page_number)
        page.text = generate([types.Part.from_bytes(data=image, mime_type="image/png"), OCR_PROMPT])

        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(page.text, encoding="utf-8")

    return pages


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        pdfs = list_pdfs()
        if not pdfs:
            print(f"PDFが見つかりません。{config.PDF_DIR} にPDFを置いてください。")
            sys.exit(1)
        target = pdfs[0]

    pages = load_pdf(target)
    scanned = [p for p in pages if p.is_scanned]
    print(f"■ {target.name}: スキャンページ {len(scanned)} / {len(pages)} ページ\n")
    if not scanned:
        print("スキャンページはありません（OCR不要）")
        sys.exit(0)

    apply_ocr(target, pages)

    for p in scanned:
        print(f"\n===== p.{p.page_number} のOCR結果（{len(p.text)}文字）=====")
        print(p.text[:800])
        if len(p.text) > 800:
            print("…（以下省略）")
