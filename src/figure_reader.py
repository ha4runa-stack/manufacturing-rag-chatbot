"""
グラフのあるページを Gemini に読ませて、グラフの内容を文章にするファイル（案C）。

なぜ必要か:
  PDFのグラフは、棒や線が「絵」なので、文字として取り出すと目盛りの数字しか残らない。
  そのままでは「2021年の設備投資額は？」のような、グラフにしか載っていない数値の質問に答えられない。
  そこで、ページを画像にして Gemini に見せ、グラフの内容を文章に書き起こしてもらう。

やること:
  1. グラフのあるページを見つける（数値1つだけの行が続くページ = グラフの目盛りがあるページ）
  2. そのページを画像にして Gemini に送り、図表ごとに「タイトル・内容・読み取れる数値」を書いてもらう
  3. 結果をファイルに保存しておき、2回目以降は保存した結果を使う（API節約・途中から再開できる）
  4. 図表1つ分を1チャンクにして返す（種類 kind="figure"。本文のチャンクとは別に追加する）

動作確認:
    .venv\\Scripts\\python.exe -m src.figure_reader            # 対象ページの一覧を表示するだけ（APIは使わない）
    .venv\\Scripts\\python.exe -m src.figure_reader 106 109    # 指定したページを読み取って表示する（保存しない）
    .venv\\Scripts\\python.exe -m src.figure_reader --all      # 全部読み取って保存する（続きから再開できる）
"""
import re
import sys
from pathlib import Path

import pymupdf
from google.genai import types

from src import config
from src.chunker import MIN_CHUNK_LENGTH, Chunk, split_text
from src.llm import generate
from src.ocr import file_hash_of
from src.pdf_loader import Page, list_pdfs, load_pdf, render_page_image


# 数値が「1つだけ」の行（例: 105 / 65.2 / -2.5 / 30% / 2021年度）。グラフの目盛りはこの形になる
_SINGLE_NUMBER_LINE = re.compile(r"^[0-9０-９.,．，%％+\-－−△▲~〜]+(年度?|月)?$")

# 図表が無かったときに Gemini に返してもらう決まり文句
NO_FIGURE = "なし"

# Geminiへの指示文（プロンプト）
FIGURE_PROMPT = f"""この画像はPDF資料の1ページです。ページの中の「グラフ・図・表」の内容を、文章で書き起こしてください。
この結果は、あとで質問に答えるための検索に使います。

出力の形（図表ごとに繰り返す）:
■ 図表の番号とタイトル（例: 図321-1　名目民間企業設備投資額の推移）
何を表した図表か（グラフの種類、縦軸・横軸、単位、対象期間など）を1〜2文で。
・読み取れる数値を、項目ごとに1行ずつ（例: 2021年：約100兆円）
・全体の傾向（増えている・減っている・最大/最小など）を1〜2文で

ルール:
- 図表に数値が書かれていれば、その数値をそのまま書く
- 目盛りから読み取った（書かれていない）数値には、必ず「約」を付ける
- 読み取れない数値は推測しない。書かない
- 単位（兆円、%、人など）を必ず書く
- 「資料：」「備考：」に書かれた出典も、図表の最後に1行で書く
- 図表の外にある本文の文章は書き写さない
- 前置きや感想は書かない
- ページに図表が1つも無い場合は「{NO_FIGURE}」とだけ書く
"""


def has_figure(page: Page) -> bool:
    """グラフのあるページか？（数値1つだけの行が FIGURE_MIN_NUMBER_LINES 行以上続くところがあるか）"""
    run = 0
    for line in page.text.split("\n"):
        if _SINGLE_NUMBER_LINE.match(line.strip()):
            run += 1
            if run >= config.FIGURE_MIN_NUMBER_LINES:
                return True
        else:
            run = 0
    return False


def figure_model() -> str:
    """グラフの読み取りに使うモデル（FIGURE_MODEL が空なら GEMINI_MODEL と同じ）"""
    return config.FIGURE_MODEL or config.GEMINI_MODEL


# 数値ラベルの位置を一緒に渡すときの追加の指示
LABEL_HINT = """

参考: このページの中の「数値だけの文字」と、その位置（座標）の一覧です。
座標は x=左からの距離, y=上からの距離（単位はポイント。ページ全体は 幅{width:.0f} × 高さ{height:.0f}）。
画像の中の位置と照らし合わせ、横軸の目盛り（年など）と x 座標が近い数値ラベルを、その年の値として対応させてください。
系列（線や棒の種類）は、画像の色・位置で判断してください。数値はこの一覧の値をそのまま使ってください。
-----
{labels}
-----"""


def number_labels(pdf_path: Path, page_number: int) -> str:
    """
    ページの中の「数値だけの文字」を、位置（座標）付きで一覧にする。

    なぜ必要か:
      画像だけを見せると、AIは「どの数値がどの年のものか」を1つずれて取り違えることがあった
      （p.60 の賃金のグラフで、製造業19個の値のうち12個がずれた）。
      PDFの中では、数値ラベルは実際にグラフ上の位置に置かれているので、
      その座標を渡すと「x座標が同じ年の目盛り」と正確に対応させられる（試験で 38/38 正解）。
    """
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        rows = [
            f"{word}  (x={(x0 + x1) / 2:.0f}, y={(y0 + y1) / 2:.0f})"
            for x0, y0, x1, y1, word, *_ in page.get_text("words")  # words = 単語ごとの文字と位置
            if _SINGLE_NUMBER_LINE.match(word.strip())
        ]
        if not rows:
            return ""
        return LABEL_HINT.format(width=page.rect.width, height=page.rect.height, labels="\n".join(rows))


def read_page(pdf_path: Path, page_number: int, model: str | None = None) -> str:
    """1ページを画像にして（数値ラベルの位置も添えて）Gemini に読ませ、図表の説明文を返す（保存はしない）"""
    image = render_page_image(pdf_path, page_number)
    prompt = FIGURE_PROMPT + number_labels(pdf_path, page_number)
    return generate([types.Part.from_bytes(data=image, mime_type="image/png"), prompt],
                    model=model or figure_model())


def _cache_path(pdf_path: Path, page_number: int, file_hash: str) -> Path:
    """読み取り結果の保存場所。例: data/figure_cache/document_1a2b3c4d5e6f/p0106.txt"""
    return config.FIGURE_CACHE_DIR / f"{pdf_path.stem}_{file_hash}" / f"p{page_number:04d}.txt"


def split_figures(description: str) -> list[tuple[str, str]]:
    """Gemini の返事を、図表ごとに分ける。戻り値は [(図表のタイトル, 説明文), ...]"""
    if description.strip() in ("", NO_FIGURE):
        return []
    figures: list[tuple[str, str]] = []
    for block in re.split(r"\n(?=■)", "\n" + description.strip()):
        block = block.strip()
        if not block:
            continue
        title = block.split("\n", 1)[0].lstrip("■").strip()
        figures.append((title, block))
    return figures


def read_all(pdf_path: Path, pages: list[Page]) -> dict[int, str]:
    """
    グラフのあるページをすべて読み取り、{ページ番号: 説明文} を返す。
    - 保存済みのページは、保存した結果を使う（APIを呼ばない）
    - 1ページ終わるごとに保存する → 途中で止まっても、次に実行すると続きから再開できる
    - 混雑などで読み取れなかったページは飛ばす（結果に入らない。次に実行したとき、もう一度試す）
    """
    pdf_path = Path(pdf_path)
    targets = [p for p in pages if not p.is_scanned and has_figure(p)]
    if not targets:
        return {}

    file_hash = file_hash_of(pdf_path)
    cached = sum(1 for p in targets if _cache_path(pdf_path, p.page_number, file_hash).exists())
    print(f"  グラフのあるページ: {len(targets)}（保存済み {cached} / これから読み取る {len(targets) - cached}）"
          f"  モデル: {figure_model()}")

    descriptions: dict[int, str] = {}
    failed: list[int] = []
    for n, page in enumerate(targets, start=1):
        cache = _cache_path(pdf_path, page.page_number, file_hash)
        if cache.exists():
            descriptions[page.page_number] = cache.read_text(encoding="utf-8")
            continue
        print(f"  [{n}/{len(targets)}] p.{page.page_number}: Geminiでグラフを読み取り中…", flush=True)
        try:
            description = read_page(pdf_path, page.page_number)
        except RuntimeError as e:  # 混雑・タイムアウトなど。このページは飛ばして先へ進む
            print(f"    → 読み取れませんでした（あとで再実行すると、もう一度試します）: {e}")
            failed.append(page.page_number)
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(description, encoding="utf-8")
        descriptions[page.page_number] = description

    if failed:
        print(f"  ⚠ 読み取れなかったページ {len(failed)}件: {failed}")
        print("    時間をおいて  python -m src.figure_reader --all  を実行すると、残りだけ読み取ります。")
    return descriptions


def figure_chunks(pdf_path: Path, pages: list[Page]) -> list[Chunk]:
    """グラフのあるページを読み取り、図表1つ分ずつチャンクにして返す"""
    descriptions = read_all(pdf_path, pages)
    chunks: list[Chunk] = []
    for page in pages:
        description = descriptions.get(page.page_number)
        if description is None:
            continue
        index = 0
        for title, text in split_figures(description):
            # 図表1つ分が長すぎるときは、本文と同じように分ける（図表タイトルは全部に付く）
            for piece, _ in split_text(text):
                if len(piece) < MIN_CHUNK_LENGTH:
                    continue
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.source}_p{page.page_number}_fig{index}",
                        text=piece,
                        source=page.source,
                        page_number=page.page_number,
                        chunk_index=index,
                        heading=page.heading,
                        figure=title,
                        kind="figure",
                    )
                )
                index += 1
    return chunks


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    pdfs = list_pdfs()
    if not pdfs:
        print(f"PDFが見つかりません。{config.PDF_DIR} にPDFを置いてください。")
        sys.exit(1)
    target = pdfs[0]
    pages = load_pdf(target)

    if "--all" in sys.argv:
        # 全部のグラフを読み取って保存だけする（ingest.py の前に、時間をかけて済ませておける）
        descriptions = read_all(target, pages)
        print(f"■ 保存済み: {len(descriptions)}ページ")
        sys.exit(0)

    page_numbers = [int(a) for a in sys.argv[1:]]
    if not page_numbers:
        found = [p.page_number for p in pages if not p.is_scanned and has_figure(p)]
        print(f"■ {target.name}: グラフのあるページ {len(found)} / {len(pages)} ページ")
        print(f"  {found}")
        sys.exit(0)

    for number in page_numbers:
        print(f"\n===== p.{number}（モデル: {figure_model()}）=====")
        print(read_page(target, number))
