"""
質問に答える「司令塔」のファイル（Step 7）。

流れ:
  1. 検索 : 質問に関係するチャンクを探す（retriever。方式は config.SEARCH_MODE で切り替え）
     - 関連度が低め（REFRAME_THRESHOLD 未満）なら、質問を資料の言葉に言い換えて検索し直す（リフレーミング）
     - それでも関連度が低い（LOW_SCORE_THRESHOLD 未満）なら、Gemini に回答を作らせずに案内を返す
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
from src.llm import generate
from src.retriever import rrf, search
from src.vector_store import SearchResult, count

# 資料に答えが無いときの決まり文句（画面側でも「見つからなかった」と判断できるように固定する）
NOT_FOUND_MESSAGE = "資料内に該当情報がありません。"

# 関連度が低くて回答を作らなかったときの案内（先頭は NOT_FOUND_MESSAGE と同じにして、画面やテストで同じ扱いにする）
LOW_SCORE_MESSAGE = (
    f"{NOT_FOUND_MESSAGE}\n\n"
    "取り込んだ資料の中に、質問と関係の深い内容が見つかりませんでした。"
    f"この資料は「{config.DOCUMENT_DESCRIPTION}」です。\n"
    "資料に出てくる言葉（例: 人手不足、賃金、設備投資、DX、サプライチェーン、補助金）を使って聞き直してみてください。"
)

# 質問の言い換え（リフレーミング）を頼むときの指示文
REFRAME_INSTRUCTION = f"""あなたは資料検索の手伝いをします。検索対象の資料は「{config.DOCUMENT_DESCRIPTION}」です。
ユーザーの質問を、この資料を検索しやすい質問文に書き換えてください。

ルール:
- くだけた言い方・あいまいな言い方は、報告書で使われる正式な言葉に直す（例: 人が足りない → 人手不足・人材確保）
- 質問の意図は変えない。質問に無い事実や数値は足さない
- 出力は書き換えた質問の1行だけ
- 資料の分野（製造業・経済・雇用・人材育成・産業政策など）と無関係な質問なら「無関係」とだけ出力する
"""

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
    status: str = "answered"       # "answered" = Gemini が回答した / "low_score" = 関連度が低いので回答を作らなかった
    search_query: str = ""         # 質問を言い換えて検索したときの、言い換えた質問（言い換えていなければ空）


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


def top_score(results: list[SearchResult]) -> float:
    """検索結果の中で、いちばん高い関連度スコア（結果が無ければ 0）"""
    return max((r.score for r in results), default=0.0)


def merge_results(result_lists: list[list[SearchResult]], top_k: int) -> list[SearchResult]:
    """複数の検索結果を、順位を合わせて（RRF）1つにまとめる。同じチャンクは関連度スコアの高い方を残す"""
    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for r in results:
            if r.chunk_id not in best or r.score > best[r.chunk_id].score:
                best[r.chunk_id] = r
    ids = rrf([[r.chunk_id for r in results] for results in result_lists], top_k=top_k)
    return [best[i] for i in ids]


def reframe(question: str) -> str:
    """質問を、資料を検索しやすい言葉に言い換える。資料と無関係・失敗したときは空文字を返す"""
    try:
        text = generate(question, system_instruction=REFRAME_INSTRUCTION).strip()
    except RuntimeError:
        return ""  # 言い換えに失敗しても、元の質問の検索結果で続ける
    line = text.splitlines()[0].strip() if text else ""
    return "" if not line or "無関係" in line else line


def answer(question: str, top_k: int = config.TOP_K) -> RagAnswer:
    """質問に、資料を根拠にして答える"""
    if count() == 0:
        raise RuntimeError("ベクトルDBが空です。先に ingest.py を実行してください。")

    # 1. 検索
    results = search(question, top_k=top_k)
    search_query = ""

    # 1-2. 関連度が低めなら、質問を言い換えて検索し直す（回答は元の質問に対して作る）
    if top_score(results) < config.REFRAME_THRESHOLD:
        reframed = reframe(question)
        if reframed and reframed != question:
            # 言い換えた質問の結果で置き換えず、元の質問の結果と順位を合わせる（RRF）。
            # 言い換えが的外れでも、元の質問で見つかっていた資料を失わないようにするため
            results = merge_results([results, search(reframed, top_k=top_k)], top_k=top_k)
            search_query = reframed

    # 1-3. それでも関連度が低ければ、Gemini に回答を作らせない（作り話の防止・費用の節約）
    if top_score(results) < config.LOW_SCORE_THRESHOLD:
        return RagAnswer(question=question, answer=LOW_SCORE_MESSAGE, sources=[],
                         status="low_score", search_query=search_query)

    # 2〜3. プロンプトを作って、Geminiに回答を作ってもらう
    reply = generate(build_prompt(question, results), system_instruction=SYSTEM_INSTRUCTION)

    return RagAnswer(question=question, answer=reply, sources=results, search_query=search_query)


def print_answer(result: RagAnswer) -> None:
    """回答と参照元をターミナルに見やすく表示する"""
    if result.search_query:
        print(f"\n（「{result.search_query}」と言い換えて検索しました）")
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
