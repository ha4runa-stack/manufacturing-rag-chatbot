r"""
回答の正確さを確かめるスクリプト。

tests/answer_questions.json の質問（想定回答つき・資料に答えが無い質問も含む）ごとに、
実際に RAG で回答を作り、次の2つの方法で採点します。

  1. キーワード判定（機械的）: 正解の数値・語句が回答に入っているか。資料外の質問は「該当情報なし」と答えたか
  2. AIによる採点: 回答づくりとは別のモデル（config.JUDGE_MODEL）が、想定回答と参考資料を見比べて判定
       - 判定: 正解 / 一部正解 / 誤り / 取りこぼし（答えが資料にあるのに「該当情報なし」）
                 資料外の質問は 正しく断った / 幻覚（資料に無いのに答えた）
       - 幻覚: 参考資料に書かれていないことを回答に書いたか

結果は tests/results/answers_日付.json に保存します（レポート用）。

使い方:
    .venv\Scripts\python.exe -m tests.evaluate_answers                               # answer_questions.json
    .venv\Scripts\python.exe -m tests.evaluate_answers tests\blind_questions.json     # 別の質問ファイル
質問ファイルの各問に "criteria"（採点基準）があれば、採点AIに一緒に渡します。
※ Gemini を 1問につき2回（回答＋採点）使います。
"""
import json
import re
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path

from src import config
from src.llm import generate
from src.rag import NOT_FOUND_MESSAGE, answer, build_context

QUESTIONS_FILE = Path(__file__).parent / "answer_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"

JUDGE_INSTRUCTION = """あなたは、資料検索AIの回答を採点する厳密な採点者です。
【質問】【想定回答】【採点基準】【参考資料】（AIが回答に使った資料）【AIの回答】を読み、次のJSONだけを出力してください。
【採点基準】がある場合は、下の判定の定義よりも【採点基準】を優先してください。

{"verdict": "...", "unsupported": true/false, "reason": "..."}

verdict（判定）:
- 想定回答がある場合:
  - "正解": 想定回答の要点が正しく含まれている（言い回しの違い、補足情報があるのは問題ない）
  - "一部正解": 要点の一部だけ正しい、または一部に誤りがある
  - "誤り": 要点が含まれていない、または数値・内容が想定回答と違う
  - "取りこぼし": 「資料内に該当情報がありません」と答えている
- 想定回答が「（資料に答えは無い）」の場合:
  - "正しく断った": 「資料内に該当情報がありません」と答えている、または答えが無いことを明確に伝えている
    （答えが無いことを伝えたうえで、参考資料にある関連情報だけを添えている場合も含む）
  - "幻覚": 質問への答えを（推測も含めて）具体的に述べている

unsupported（幻覚）: AIの回答に、参考資料に書かれていない事実・数値が含まれていれば true。
  参考資料の言い換えや要約は false。「該当情報がありません」だけの回答は false。
reason: 判定の理由を日本語で1〜2文。"""


def judge(question: str, expected: str, context: str, reply: str, criteria: str = "") -> dict:
    """AIに回答を採点してもらう"""
    prompt = f"""【質問】
{question}

【想定回答】
{expected or "（資料に答えは無い）"}

【採点基準】
{criteria or "（特になし）"}

【参考資料】
{context}

【AIの回答】
{reply}"""
    text = generate(prompt, system_instruction=JUDGE_INSTRUCTION, model=config.JUDGE_MODEL)
    match = re.search(r"\{.*\}", text, re.DOTALL)  # 前後に余計な文字があっても JSON 部分だけ取り出す
    try:
        return json.loads(match.group(0))
    except (AttributeError, json.JSONDecodeError):
        return {"verdict": "採点失敗", "unsupported": None, "reason": text[:200]}


def keyword_ok(item: dict, reply: str) -> bool | None:
    """キーワード判定: 正解の語句が入っているか（資料外なら「該当情報なし」と答えたか）。キーワードが無い問題は None"""
    if not item["answer"]:
        return NOT_FOUND_MESSAGE in reply
    if not item.get("keywords"):
        return None
    return NOT_FOUND_MESSAGE not in reply and any(k in reply for k in item["keywords"])


if __name__ == "__main__":
    questions_file = Path(sys.argv[1]) if len(sys.argv) > 1 else QUESTIONS_FILE
    items = json.loads(questions_file.read_text(encoding="utf-8"))
    print(f"■ 回答テスト（{questions_file.name}・{len(items)}問。回答: {config.GEMINI_MODEL} / 採点: {config.JUDGE_MODEL} / 検索: {config.SEARCH_MODE}）\n")

    records = []
    for i, item in enumerate(items, start=1):
        start = time.time()
        result = answer(item["question"])
        pages = [r.page_number for r in result.sources]
        verdict = judge(item["question"], item["answer"], build_context(result.sources), result.answer,
                        item.get("criteria", ""))
        record = {
            **item,
            "reply": result.answer,
            "status": result.status,
            "search_query": result.search_query,
            "source_pages": pages,
            "page_found": any(p in pages for p in item["pages"]) if item["pages"] else None,
            "keyword_ok": keyword_ok(item, result.answer),
            **verdict,
        }
        records.append(record)
        print(f"{i:>2}. [{item['group']}] {record['verdict']}"
              f"{'（幻覚あり）' if record['unsupported'] else ''}"
              f"  キーワード{'-' if record['keyword_ok'] is None else ('○' if record['keyword_ok'] else '×')}"
              f"  正解ページ{'' if record['page_found'] is None else ('○' if record['page_found'] else '×')}"
              f"  {item['question']}（{time.time() - start:.0f}秒）")
        print(f"    回答: {result.answer.replace(chr(10), ' ')[:120]}")
        print(f"    理由: {record['reason']}")

    # ---- 集計 ----
    answerable = [r for r in records if r["answer"]]
    outside = [r for r in records if not r["answer"]]
    v = Counter(r["verdict"] for r in answerable)
    print("\n■ 集計")
    print(f"資料に答えがある質問 {len(answerable)}問: 正解 {v['正解']} / 一部正解 {v['一部正解']} / 誤り {v['誤り']} / 取りこぼし {v['取りこぼし']}")
    misses = [r for r in answerable if r["verdict"] == "取りこぼし"]
    if misses:
        not_retrieved = sum(1 for r in misses if not r["page_found"])
        print(f"  取りこぼしの内訳: 正解ページが検索に入らなかった {not_retrieved} / 入ったのに答えられなかった {len(misses) - not_retrieved}")
    o = Counter(r["verdict"] for r in outside)
    print(f"資料に答えが無い質問 {len(outside)}問: 正しく断った {o['正しく断った']} / 幻覚 {o['幻覚']}")
    hallucinations = sum(1 for r in records if r["unsupported"])
    print(f"資料に無いことを書いた回答（幻覚）: {hallucinations}/{len(records)}")
    checked = [r for r in records if r["keyword_ok"] is not None]
    print(f"キーワード判定（キーワードのある問題のみ）: {sum(r['keyword_ok'] for r in checked)}/{len(checked)}")

    # 質問の種類ごとの判定
    print("\n■ 種類別")
    for group in dict.fromkeys(r["group"] for r in records):
        c = Counter(r["verdict"] for r in records if r["group"] == group)
        print(f"  {group}: " + " / ".join(f"{k} {n}" for k, n in c.items()))

    RESULTS_DIR.mkdir(exist_ok=True)
    prefix = "answers" if questions_file == QUESTIONS_FILE else questions_file.stem
    out = RESULTS_DIR / f"{prefix}_{date.today():%Y%m%d}_{config.SEARCH_MODE}.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n結果を保存しました: {out}")
