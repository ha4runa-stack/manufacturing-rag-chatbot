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
import re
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
    text: str          # ページから取り出した本文（ページ端の見出し・ページ番号は除く）
    is_scanned: bool   # True ならスキャンページ（OCRが必要）
    heading: str = ""  # このページが属する章・節（例: "第2章 就業動向… > 第1節 ものづくり人材の…"）


# ============================================================
# ページ端の見出しを取り出す
# ============================================================
def _clip_text(pdf_page: pymupdf.Page, rect: pymupdf.Rect) -> list[tuple[float, str]]:
    """rect の範囲にある文字を、(縦の位置, 文字) のリストで返す"""
    lines = []
    for block in pdf_page.get_text("dict", clip=rect)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((line["bbox"][1], text))
    return lines


def _read_heading(pdf_page: pymupdf.Page) -> str:
    """ページの上の端（章）と右の端（節）から見出しを作る。見出しが無ければ "" を返す。"""
    w, h = pdf_page.rect.width, pdf_page.rect.height

    # 上の端: 「第2 章」と「就業動向と人材確保・育成」が別々の文字として並んでいる
    top = [t for _, t in _clip_text(pdf_page, pymupdf.Rect(0, 0, w, config.HEADER_TOP_MARGIN))]
    number = next((t for t in top if re.fullmatch(r"第\s*\S+\s*章", t)), "")
    title = "".join(t for t in top if t != number)
    # 「業　況」「目  次」のような字間のスペースを消す
    chapter = f"{re.sub(r'\s', '', number)} {re.sub(r'\s', '', title)}".strip()

    # 右の端: 縦書きで1文字ずつ並んでいるので、上から順につなげる
    side_rect = pymupdf.Rect(w - config.SIDE_MARGIN, config.HEADER_TOP_MARGIN, w, h - config.FOOTER_MARGIN)
    side = "".join(t for _, t in sorted(_clip_text(pdf_page, side_rect)))
    side = re.sub(r"\s", "", side)                     # "S o c i e t y" → "Society"
    section = re.sub(r"^(第\S+?節)", r"\1 ", side)    # "第１節ものづくり…" → "第１節 ものづくり…"

    return " > ".join(part for part in (chapter, section) if part)


def _fill_missing_headings(pages: list["Page"]) -> None:
    """見出しの無いページ（見開きの左ページ等）に、前後のページの見出しを当てはめる。

    - 前後のページの見出しが同じ → それを使う
    - 前後で違う（節の切れ目）→ ページ内に「1．」で始まる行があれば新しい節が始まっているので次、
      無ければ前の節の続きなので前の見出しを使う
    - 「目次」「参考文献」のような章ではない見出しは、前後が同じときだけ使う
      （表紙や扉ページに「目次」が付かないようにするため）
    """
    def is_chapter(heading: str) -> bool:
        return bool(re.match(r"第\S+章", heading))

    found = [p.heading for p in pages]  # 元々ページに印刷されていた見出し
    previous_any = ""   # 直前のページの見出し（何でも）
    previous = ""       # 直前の「章」の見出し（目次などを挟むとリセット）
    for i, page in enumerate(pages):
        if found[i]:
            previous_any = found[i]
            previous = found[i] if is_chapter(found[i]) else ""
            continue
        following = next((h for h in found[i + 1:] if h), "")
        if following and following == previous_any:
            page.heading = following                       # 前後が同じ
        elif not is_chapter(following):
            page.heading = previous                        # 次が目次等 → 次は使わない
        elif not previous or re.search(r"^\s*1[．.]", page.text, re.M):
            page.heading = following                       # 新しい節が始まっている
        else:
            page.heading = previous                        # 前の節の続き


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
            w, h = pdf_page.rect.width, pdf_page.rect.height
            # 本文の範囲 = ページから上・右・下の端を除いた部分
            body_rect = pymupdf.Rect(0, config.HEADER_TOP_MARGIN, w - config.SIDE_MARGIN, h - config.FOOTER_MARGIN)
            text = pdf_page.get_text(clip=body_rect).strip()
            pages.append(
                Page(
                    source=pdf_path.name,
                    page_number=index + 1,  # プログラムは0から数えるので +1
                    text=text,
                    # 空白・改行を除いた文字数で判定する
                    is_scanned=len("".join(text.split())) < config.MIN_TEXT_LENGTH,
                    heading=_read_heading(pdf_page),
                )
            )
    _fill_missing_headings(pages)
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

    # 見出しが切り替わるページだけ表示する
    print("\n■ 見出し（章・節）の切り替わり")
    last = None
    for p in pages:
        if p.heading != last:
            print(f"  p.{p.page_number:<4} {p.heading or '（見出しなし）'}")
            last = p.heading
    if scanned:
        print(f"\nスキャンページ番号: {scanned}")
