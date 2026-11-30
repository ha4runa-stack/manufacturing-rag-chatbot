"""
PDFをページごとに読み込むファイル（Step 2）。

やること:
  1. PDFを開いて、1ページずつ文字を取り出す
  2. 文字がほとんど無いページは「スキャンページ」と判定する
     （スキャンページは Step 3 の OCR で文字起こしする）
  3. OCR用に、ページを画像（PNG）に変換する機能も用意しておく

動作確認:
    .venv\\Scripts\\python.exe -m src.pdf_loader              # data/pdfs/ の最初のPDF
    .venv\\Scripts\\python.exe -m src.pdf_loader <PDFのパス>  # 指定したPDF
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src import config


@dataclass
class Page:
    """PDFの1ページ分の情報をまとめた入れ物"""

    source: str        # ファイル名（例: "manual.pdf"）→ 回答時に参照元として表示
    page_number: int   # ページ番号（人間に合わせて1から数える）
    text: str          # ページから取り出した文字
    is_scanned: bool   # True ならスキャンページ（OCRが必要）


def list_pdfs(folder: Path = config.PDF_DIR) -> list[Path]:
    """フォルダ内のPDFファイルを名前順で返す"""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".pdf")


def load_pdf(pdf_path: Path) -> list[Page]:
    """PDFを開いて、ページごとの Page のリストを返す。

    開けないPDF（壊れている・パスワード付き等）は RuntimeError を出す。
    呼び出し側（ingest.py）でこのエラーを受け止めて、そのファイルだけスキップする。
    """
    pdf_path = Path(pdf_path)
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"PDFを開けませんでした: {pdf_path.name}（{e}）") from e

    # with を使うと、処理が終わったら自動でPDFを閉じてくれる
    with doc:
        if doc.needs_pass:
            raise RuntimeError(f"パスワード付きのPDFは読み込めません: {pdf_path.name}")

        pages = []
        for index, pdf_page in enumerate(doc):
            text = pdf_page.get_text().strip()
            pages.append(
                Page(
                    source=pdf_path.name,
                    page_number=index + 1,  # プログラムは0から数えるので +1
                    text=text,
                    # 空白・改行を除いた文字数で判定する
                    is_scanned=len("".join(text.split())) < config.MIN_TEXT_LENGTH,
                )
            )
    return pages


def render_page_image(pdf_path: Path, page_number: int, dpi: int = config.OCR_DPI) -> bytes:
    """指定したページを画像（PNG形式のデータ）に変換して返す。OCR（Step 3）で使う。"""
    with pymupdf.open(pdf_path) as doc:
        pixmap = doc[page_number - 1].get_pixmap(dpi=dpi)
        return pixmap.tobytes("png")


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
    scanned = [p.page_number for p in pages if p.is_scanned]

    print(f"■ {target.name}: 全{len(pages)}ページ（スキャンページ: {len(scanned)}ページ）\n")
    for p in pages[:5]:  # 長くなるので最初の5ページだけ表示
        kind = "スキャン" if p.is_scanned else "テキスト"
        preview = p.text.replace("\n", " ")[:60]
        print(f"  p.{p.page_number:<4} [{kind}] {len(p.text):>5}文字 | {preview}")
    if len(pages) > 5:
        print(f"  ...（残り {len(pages) - 5} ページ）")
    if scanned:
        print(f"\nスキャンページ番号: {scanned}")
