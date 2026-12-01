"""
質問に答える「司令塔」のファイル（Step 7）。

流れ:
  1. 検索 : 質問をベクトルにして、意味が近いチャンクをベクトルDBから探す（embedder / vector_store）
  2. 準備 : 見つけたチャンクを「参考資料」として、質問と一緒に1つの文章（プロンプト）にまとめる
  3. 生成 : Geminiに「参考資料だけを根拠に答えて」と頼み、回答を受け取る（llm）
  4. 回答と、根拠にしたページ（参照元）を返す

動作確認:
    .venv\\Scripts\\python.exe -m src.rag                  # 質問を何回でも入力できる（終わるときは空のままEnter）
    .venv\\Scripts\\python.exe -m src.rag "知りたいこと"   # 1回だけ質問する
"""
import sys
import time
from dataclasses import dataclass

from src import config
from src.embedder import embed_query
from src.llm import generate
from src.vector_store import SearchResult, count, search

# 資料に答えが無いときの決まり文句（画面側でも「見つからなかった」と判断できるように固定する）
NOT_FOUND_MESSAGE = "資料内に該当情報がありません。"

# AIの役割とルール（どの質問でも同じなので、質問とは分けて渡す）
SYSTEM_INSTRUCTION = f"""あなたは、製造業の社内資料について質問に答えるアシスタントです。

ルール:
- 回答は、ユーザーが渡す【参考資料】に書かれている内容だけを根拠にする
- 自分の知識や推測で、資料に無いことを付け足さない
- 参考資料に答えが無い場合は「{NOT_FOUND_MESSAGE}」とだけ答える
- 根拠にした資料の番号を、文の終わりに [資料1] のように付ける（複数なら [資料1][資料3]）
- 数値（割合・金額・年など）は、資料に書かれているとおりに正確に書く
- 「AIがグラフから読み取った内容」の資料にある「約」の付いた数値は目安なので、回答でも「約」を付ける
- 日本語で、初めて読む人にもわかるように簡潔に答える。必要なら箇条書きを使う
"""


@dataclass
class RagAnswer:
    """回答1回分"""

    question: str                  # 質問
    answer: str                    # Geminiの回答
    sources: list[SearchResult]    # 参考資料として渡したチャンク（[資料1] が sources[0]）


def build_context(results: list[SearchResult]) -> str:
    """検索結果を、AIに渡す【参考資料】の文章にまとめる"""
    blocks = []
    for i, r in enumerate(results, start=1):
        header = f"[資料{i}] {r.source} p.{r.page_number}"
        if r.heading:
            header += f"／見出し: {r.heading}"
        if r.figure:
            header += f"／図表: {r.figure}"
        if r.kind == "figure":
            header += "／AIがグラフから読み取った内容"
        blocks.append(f"{header}\n{r.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """参考資料と質問を、Geminiに送る1つの文章（プロンプト）にまとめる"""
    return f"""【参考資料】
{build_context(results)}

【質問】
{question}"""


def answer(question: str, top_k: int = config.TOP_K) -> RagAnswer:
    """質問に、資料を根拠にして答える"""
    if count() == 0:
        raise RuntimeError("ベクトルDBが空です。先に ingest.py を実行してください。")

    # 1. 検索
    results = search(embed_query(question), top_k=top_k)

    # 2〜3. プロンプトを作って、Geminiに回答を作ってもらう
    reply = generate(build_prompt(question, results), system_instruction=SYSTEM_INSTRUCTION)

    return RagAnswer(question=question, answer=reply, sources=results)


def print_answer(result: RagAnswer) -> None:
    """回答と参照元をターミナルに見やすく表示する"""
    print(f"\n■ 回答\n{result.answer}\n")
    print("■ 参考にした資料")
    for i, r in enumerate(result.sources, start=1):
        print(f"  [資料{i}] p.{r.page_number:<4} 似ている度 {r.score:.3f}  {r.heading}")


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    questions = sys.argv[1:]
    if questions:
        for q in questions:
            start = time.time()
            print_answer(answer(q))
            print(f"（{time.time() - start:.1f}秒）\n")
    else:
        print("質問を入力してください（終わるときは何も入力せずにEnter）")
        while True:
            q = input("\n質問> ").strip()
            if not q:
                break
            start = time.time()
            print_answer(answer(q))
            print(f"（{time.time() - start:.1f}秒）")
