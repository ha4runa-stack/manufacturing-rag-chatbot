r"""
関連度が低いときの制御（言い換え・回答しない判定）を確かめるスクリプト。

tests/low_score_questions.json の
  - くだけた質問（資料に答えがある）: 誤って断らず、正しく答えられるか
  - 無関係な質問（資料に答えが無い）: 断れるか。Gemini に回答を作らせずに断れたか
を、言い換えあり（今の設定）と言い換えなし（REFRAME_THRESHOLD=0）で比べます。

使い方:
    .venv\Scripts\python.exe -m tests.evaluate_low_score
※ Gemini を使います（回答＋言い換え。1回あたり最大36問ぶん）。
"""
import json
from pathlib import Path

from src import config
from src.rag import NOT_FOUND_MESSAGE, answer, top_score

QUESTIONS_FILE = Path(__file__).parent / "low_score_questions.json"


def run(items: list[dict], reframe_threshold: float) -> dict:
    config.REFRAME_THRESHOLD = reframe_threshold
    label = "言い換えあり" if reframe_threshold else "言い換えなし"
    print(f"\n■ {label}（言い換え: 関連度 {reframe_threshold} 未満 / 回答しない: {config.LOW_SCORE_THRESHOLD} 未満）")
    stats = {"正解": 0, "誤って断った": 0, "答えたが不正解": 0, "断った": 0, "うちGeminiを使わず断った": 0, "断れなかった": 0}
    for item in items:
        result = answer(item["question"])
        declined = result.answer.strip().startswith(NOT_FOUND_MESSAGE)
        pages = [r.page_number for r in result.sources]
        if item["keywords"]:  # 資料に答えがある質問
            if declined:
                key = "誤って断った"
            elif any(k in result.answer for k in item["keywords"]):
                key = "正解"
            else:
                key = "答えたが不正解"
        else:  # 無関係な質問
            key = "断った" if declined else "断れなかった"
            if result.status == "low_score":
                stats["うちGeminiを使わず断った"] += 1
        stats[key] += 1
        reframed = f" → 言い換え「{result.search_query}」" if result.search_query else ""
        score = f"{top_score(result.sources):.3f}" if result.sources else "  -  "
        page_mark = ("○" if any(p in pages for p in item["pages"]) else "×") if item["pages"] and pages else " "
        print(f"  {key:<8} 関連度{score} 正解ページ{page_mark} {item['question']}{reframed}")
        if key in ("答えたが不正解", "断れなかった"):
            print(f"      回答: {result.answer.replace(chr(10), ' ')[:120]}")
    return stats


if __name__ == "__main__":
    items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    n_ans = sum(1 for i in items if i["keywords"])
    n_out = len(items) - n_ans
    original = config.REFRAME_THRESHOLD
    results = {"言い換えなし": run(items, 0), "言い換えあり": run(items, original)}

    print(f"\n■ 集計（くだけた質問 {n_ans}問 / 無関係な質問 {n_out}問）")
    print(f"{'':<10}{'正解':>6}{'誤って断った':>10}{'不正解':>6}{'断った':>8}{'Gemini不使用':>12}{'断れず':>6}")
    for label, s in results.items():
        print(f"{label:<10}{s['正解']:>6}{s['誤って断った']:>10}{s['答えたが不正解']:>8}"
              f"{s['断った']:>8}{s['うちGeminiを使わず断った']:>12}{s['断れなかった']:>8}")
