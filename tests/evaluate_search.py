r"""
検索の精度を数字で確かめ、3つの検索方式（vector / bm25 / hybrid）を比べるスクリプト。

tests/questions.json・figure_questions.json・keyword_questions.json の「質問」と「答えが載っているページ」を使って、
検索結果の上位に正解のページが入っているかを調べます。
（回答は作らないので Gemini は使いません。無料・数十秒で終わります）

指標:
  1位正解率 : 1位のチャンクが正解ページだった割合
  正解率    : 上位 TOP_K 件に正解ページが入った割合
  順位スコア: 1位=1点, 2位=0.5点, 3位=0.33点…の平均（MRR。上位に出るほど高い）

使い方（先に ingest.py でDBを作っておく）:
    .venv\Scripts\python.exe -m tests.evaluate_search              # 3方式を比べる
    .venv\Scripts\python.exe -m tests.evaluate_search hybrid       # 1方式だけ
"""
import json
import sys
from pathlib import Path

from src import config
from src.retriever import MODES, search
from src.vector_store import count

QUESTION_FILES = {
    "文章": Path(__file__).parent / "questions.json",
    "グラフ": Path(__file__).parent / "figure_questions.json",
    "キーワード": Path(__file__).parent / "keyword_questions.json",  # 施策名・略語・固有名詞で探す質問
}


def load_questions() -> list[dict]:
    items = []
    for group, path in QUESTION_FILES.items():
        for item in json.loads(path.read_text(encoding="utf-8")):
            items.append({"group": group, "question": item["question"], "pages": item["pages"]})
    return items


def find_rank(question: str, pages: list[int], mode: str) -> tuple[int | None, list[int]]:
    """正解ページが何位に出てきたか（出てこなければ None）と、検索結果のページ一覧を返す"""
    found_pages = [r.page_number for r in search(question, mode=mode)]
    rank = next((i + 1 for i, p in enumerate(found_pages) if p in pages), None)
    return rank, found_pages


if __name__ == "__main__":
    if count() == 0:
        print("ベクトルDBが空です。先にPDFを取り込んでください。")
        raise SystemExit(1)

    modes = sys.argv[1:] or list(MODES)
    items = load_questions()
    ranks = {mode: [] for mode in modes}

    print(f"■ 検索テスト（{len(items)}問。上位{config.TOP_K}件に正解ページが入るか）\n")
    print("  " + "  ".join(f"{m:<7}" for m in modes) + "  正解p.   質問")
    for item in items:
        cells = []
        for mode in modes:
            rank, _ = find_rank(item["question"], item["pages"], mode)
            ranks[mode].append(rank)
            cells.append(f"{rank}位" if rank else "圏外")
        print("  " + "  ".join(f"{c:<7}" for c in cells) + f"  {str(item['pages']):<8} [{item['group']}] {item['question']}")

    n = len(items)
    print(f"\n{'方式':<8}{'1位正解率':>10}{'正解率':>10}{'順位スコア':>10}")
    for mode in modes:
        r = ranks[mode]
        top1 = sum(1 for x in r if x == 1)
        hits = sum(1 for x in r if x)
        mrr = sum(1 / x for x in r if x) / n
        print(f"{mode:<8}{top1:>6}/{n}{hits:>8}/{n}{mrr:>12.2f}")

    # 質問の種類ごとの順位スコア（どの方式がどんな質問に強いかを見る）
    groups = list(QUESTION_FILES)
    print(f"\n順位スコア（質問の種類別）\n{'方式':<8}" + "".join(f"{g:>10}" for g in groups))
    for mode in modes:
        cells = []
        for g in groups:
            r = [x for x, item in zip(ranks[mode], items) if item["group"] == g]
            cells.append(f"{sum(1 / x for x in r if x) / len(r):>12.2f}")
        print(f"{mode:<8}" + "".join(cells))
