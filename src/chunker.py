"""
ページの文章を「チャンク（小さなかたまり）」に分割するファイル（Step 4）。

やること:
  1. PDFから取り出した文字のクセを整える（不要な改行・制御文字など）
  2. 「。」や改行の位置で文に区切る
  3. 文をつなげて約500文字のチャンクにする。前後のチャンクは約100文字重ねる
  4. 各チャンクに「ファイル名・ページ番号・章節の見出し」を付ける
  5. 図表の途中から始まるチャンクには、その図表のタイトルを付ける

※ チャンクはページをまたがないようにしています。
  またぐと「何ページを参照したか」が曖昧になるためです。

動作確認:
    .venv\\Scripts\\python.exe -m src.chunker              # data/pdfs/ の最初のPDF
    .venv\\Scripts\\python.exe -m src.chunker <PDFのパス>  # 指定したPDF
"""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from src import config
from src.pdf_loader import Page

# これより長い行は「本文が途中で折り返された行」とみなし、次の行とつなげる
WRAPPED_LINE_LENGTH = 30
# ページ最後のチャンクがこれより短ければ、1つ前のチャンクにくっつける
MIN_TAIL_LENGTH = 100
# これより短いチャンクは捨てる（ページ番号だけ等）
MIN_CHUNK_LENGTH = 10

# 図表のタイトル行。例: 「図120-8　直近3年間で…」「コラム図1-1　…」「表211-1　…」
# 番号の後ろに全角スペースがあるものだけ（本文中の「（図120-8）」と区別するため）
FIGURE_TITLE = re.compile(r"^(?:コラム)?[図表]\s?[0-9０-９]+[-－][0-9０-９]+　")
# 図表の終わりの目印（図表の下に出典が書かれている）
FIGURE_END = re.compile(r"^(?:資料|出所|出典)[：:]")


@dataclass
class Chunk:
    """1チャンク分の情報"""

    chunk_id: str      # 重複しないID（例: "document.pdf_p30_c1"）。ベクトルDBで使う
    text: str          # チャンクの本文（画面に表示する文章）
    source: str        # ファイル名
    page_number: int   # ページ番号
    chunk_index: int   # そのページの中で何番目のチャンクか（0から）
    heading: str = ""  # 章・節の見出し
    figure: str = ""   # 図表の途中から始まるとき、その図表のタイトル
    kind: str = "text" # 種類: "text" = PDFの本文 / "figure" = AIがグラフを読み取って文章にしたもの

    @property
    def text_for_embedding(self) -> str:
        """ベクトルに変換するときの文章 = 見出し・図表タイトル + 本文。
        本文だけだと「何の話か」がわからないチャンクも、見出しがあれば検索で見つけやすくなる。"""
        context = [s for s in (self.heading, self.figure) if s]
        if not context:
            return self.text
        return f"[{' ／ '.join(context)}]\n{self.text}"


# ============================================================
# 1. 文字のクセを整える
# ============================================================
def clean_text(text: str) -> str:
    # (a) 目に見えない制御文字を消す（改行とタブは残す）
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)

    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]  # 空行を消す

    merged: list[str] = []
    in_vertical = False  # 今、縦書きの文字をまとめている途中か
    prev_line = ""       # 1つ前の「元の行」（つなげる前の行）
    for line in lines:
        if merged:
            # (b) 縦書き対策: 1文字だけの行が続いたら1行にまとめる
            #     例: 「生」「産」「・」「出」「荷」→「生産・出荷」
            if len(line) == 1 and (in_vertical or len(prev_line) == 1):
                merged[-1] += line
                in_vertical = True
                prev_line = line
                continue
            in_vertical = False
            # (c) 折り返し対策: 1つ前の元の行が長く、「。」で終わっていなければ、
            #     この行はその続きとみなしてつなげる（図表タイトルの行は除く）
            wrapped = (len(prev_line) >= WRAPPED_LINE_LENGTH
                       and not prev_line.endswith(("。", "：", ":"))
                       and not FIGURE_TITLE.match(prev_line))
            if wrapped:
                merged[-1] += line
                # 注の番号（「影響¹の有無」の「1」）が1行になっていても、折り返しの判定を続ける
                if not re.fullmatch(r"\d{1,2}", line):
                    prev_line = line
                continue
        merged.append(line)
        prev_line = line
    return "\n".join(merged)


# ============================================================
# 2. 文に区切る
# ============================================================
def split_sentences(text: str) -> list[str]:
    """「。」または改行のところで区切る。区切り文字は前の文に残す。"""
    # (?<=。) は「。の直後」という意味。そこと改行で分割する
    pieces = re.split(r"(?<=。)|\n", text)
    return [p.strip() for p in pieces if p.strip()]


# ============================================================
# 3. 文をつなげてチャンクにする
# ============================================================
def _split_long_sentence(sentence: str, size: int, overlap: int) -> list[str]:
    """1文だけで size を超える場合は、仕方ないので文字数で切る（重なり付き）"""
    step = size - overlap
    return [sentence[i:i + size] for i in range(0, len(sentence) - overlap, step)]


def split_text(text: str, size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[tuple[str, str]]:
    """文章を size 文字程度のチャンクに分ける。

    返り値は (チャンクの本文, 図表タイトル) のリスト。
    図表タイトルは「図表の途中から始まり、本文にタイトルが入っていない」チャンクだけに入る。
    """
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_split_long_sentence(s, size, overlap) if len(s) > size else [s])

    # 各文について「その文の時点でどの図表の中にいるか」を記録しておく
    figure_at: list[str] = []
    current_figure = ""
    for s in sentences:
        if FIGURE_TITLE.match(s):
            current_figure = s
        figure_at.append(current_figure)
        if FIGURE_END.match(s):
            current_figure = ""  # 出典が出てきたら図表はおしまい

    def joined(indexes: list[int]) -> str:
        return "\n".join(sentences[k] for k in indexes)

    groups: list[list[int]] = []  # チャンクごとの「文の番号」のリスト
    current: list[int] = []
    carried = 0                    # current の先頭のうち、前のチャンクから引き継いだ文の数

    for k in range(len(sentences)):
        # この文を足すとサイズを超える → 今のチャンクを確定して、新しいチャンクを始める
        if current and len(joined(current + [k])) > size:
            groups.append(current)
            # 重なり: 前のチャンクの「後ろの方の文」を、合計 overlap 文字以内で引き継ぐ
            carry: list[int] = []
            for prev in reversed(current):
                if len(joined([prev] + carry)) > overlap:
                    break
                carry.insert(0, prev)
            # 引き継いだ分＋次の文でサイズを超えるなら、引き継ぎを前から減らす
            while carry and len(joined(carry + [k])) > size:
                carry.pop(0)
            current, carried = carry, len(carry)
        current.append(k)

    if current:
        new_part = current[carried:]  # 引き継ぎ分を除いた、このチャンクだけの文
        # 最後のチャンクが短い切れ端なら、1つ前のチャンクにくっつける
        if groups and len(joined(new_part)) < MIN_TAIL_LENGTH:
            groups[-1].extend(new_part)
        else:
            groups.append(current)

    results: list[tuple[str, str]] = []
    for g in groups:
        body = joined(g)
        figure = figure_at[g[0]]
        # タイトルが本文に入っているなら、わざわざ付けなくてよい
        if figure and figure in body:
            figure = ""
        results.append((body, figure))
    return results


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    """全ページをチャンクに分けて、ファイル名・ページ番号・見出しを付けて返す"""
    chunks: list[Chunk] = []
    for page in pages:
        pieces = split_text(clean_text(page.text))
        # ページ番号だけ等の短すぎるチャンクは、検索の邪魔になるので捨てる
        pieces = [(t, f) for t, f in pieces if len(t) >= MIN_CHUNK_LENGTH]
        for i, (text, figure) in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.source}_p{page.page_number}_c{i}",
                    text=text,
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=i,
                    heading=page.heading,
                    figure=figure,
                )
            )
    return chunks


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    from src.ocr import apply_ocr
    from src.pdf_loader import list_pdfs, load_pdf

    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
    else:
        pdfs = list_pdfs()
        if not pdfs:
            print(f"PDFが見つかりません。{config.PDF_DIR} にPDFを置いてください。")
            sys.exit(1)
        target = pdfs[0]

    pages = apply_ocr(target, load_pdf(target))
    chunks = chunk_pages(pages)
    lengths = [len(c.text) for c in chunks]

    print(f"\n■ {target.name}: {len(pages)}ページ → {len(chunks)}チャンク")
    print(f"  文字数: 平均 {sum(lengths) // len(lengths)} / 最小 {min(lengths)} / 最大 {max(lengths)}")
    print(f"  見出し付き: {sum(1 for c in chunks if c.heading)} / 図表タイトルを補ったもの: "
          f"{sum(1 for c in chunks if c.figure)}\n")

    # 例として、30ページ目のチャンクを全部表示する（無ければ最初のページ）
    # ベクトルに変換するときの形（見出し付き）で表示する
    sample_page = 30 if len(pages) >= 30 else 1
    for c in chunks:
        if c.page_number == sample_page:
            print(f"----- {c.chunk_id}（本文 {len(c.text)}文字）-----")
            print(c.text_for_embedding)
            print()
