r"""
検索の精度を数字で確かめるスクリプト。

tests/questions.json の「質問」と「答えが載っているページ」を使って、
検索結果の上位に正解のページが入っているかを調べます。
設定（チャンクサイズ・Embeddingモデル等）を変えたときに、
良くなったのか悪くなったのかを比べるために使います。

使い方（先に ingest.py などでベクトルDBを作っておく）:
    .venv\Scripts\python.exe -m tests.evaluate_search
"""
import json
from pathlib import Path

from src import config
from src.embedder import embed_query
from src.vector_store import count, search

QUESTIONS_FILE = Path(__file__).parent / "questions.json"

if __name__ == "__main__":
    if count() == 0:
        print("ベクトルDBが空です。先にPDFを取り込んでください。")
        raise SystemExit(1)

    items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    hits = 0
    rank_points = 0.0

    print(f"■ 検索テスト（上位{config.TOP_K}件に正解ページが入るか）\n")
    for item in items:
        results = search(embed_query(item["question"]))
        found_pages = [r.page_number for r in results]
        # 正解ページが何位に出てきたか（出てこなければ None）
        rank = next((i + 1 for i, p in enumerate(found_pages) if p in item["pages"]), None)
        if rank:
            hits += 1
            rank_points += 1 / rank  # 1位なら1点、2位なら0.5点、…
        mark = f"○ {rank}位" if rank else "× 圏外"
        print(f"  {mark:<6} 正解p.{item['pages']}  検索結果p.{found_pages}  {item['question']}")

    n = len(items)
    print(f"\n正解率（上位{config.TOP_K}件に入った割合）: {hits}/{n} = {hits / n:.0%}")
    print(f"順位スコア（1位=1点, 2位=0.5点, 3位=0.33点…の平均）: {rank_points / n:.2f}")
