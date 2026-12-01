r"""
グラフにしか答えが書かれていない質問で、回答が正しいかを確かめるスクリプト（案C の効果の確認用）。

tests/figure_questions.json の質問ごとに、実際に RAG で回答を作り、
  - 回答の中に正解の数値（keywords のどれか）が入っているか
  - 正解のページが参考資料（検索結果）に入っているか
を調べます。

使い方:
    .venv\Scripts\python.exe -m tests.evaluate_figures
"""
import json
from pathlib import Path

from src.rag import answer

QUESTIONS_FILE = Path(__file__).parent / "figure_questions.json"

if __name__ == "__main__":
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    correct = found = 0
    for q in questions:
        result = answer(q["question"])
        is_correct = any(k in result.answer for k in q["keywords"])
        pages = [r.page_number for r in result.sources]
        kinds = [r.kind for r in result.sources]
        page_found = any(p in pages for p in q["pages"])
        correct += is_correct
        found += page_found
        print(f"{'○' if is_correct else '×'} {q['question']}")
        print(f"   正解: {q['answer']}（p.{q['pages']}）  検索結果: {list(zip(pages, kinds))}")
        print(f"   回答: {result.answer.replace(chr(10), ' ')[:150]}\n")

    n = len(questions)
    print(f"回答の正解率: {correct}/{n}   正解ページが検索結果に入った割合: {found}/{n}")
