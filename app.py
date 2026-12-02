"""
チャット画面（Step 8）。Streamlit を使って、ブラウザで質問できるようにします。

起動方法:
    .venv\\Scripts\\streamlit.exe run app.py
→ ブラウザが自動で開きます（開かなければ http://localhost:8501 を開く）
終了するときは、ターミナルで Ctrl + C を押します。

Streamlit のしくみ（ポイント）:
  画面で何か操作する（質問を送る等）たびに、このファイルが「上から最後まで」もう一度実行されます。
  そのため、会話の履歴のように消えてほしくないものは st.session_state（画面ごとの保存場所）に入れておきます。

回答と参考資料の表示について:
  回答の中の [資料1] をクリックすると、下の参考資料の1番が開くようにしています。
  Streamlit の部品だけでは「クリックで折りたたみを開く」ができないので、
  この部分だけ HTML（＋小さな JavaScript）で組み立てて st.html で表示しています。
"""
import html
import re
import threading
from datetime import datetime, timedelta, timezone

import streamlit as st
from markdown_it import MarkdownIt

from src import config
from src.embedder import get_model
from src.rag import NOT_FOUND_MESSAGE, RagAnswer, answer
from src.vector_store import SearchResult, count

st.set_page_config(page_title="Manufacturing Insight", page_icon="🏭")

SCORE_HELP = "質問と検索された文章の意味的な近さを示す指標です。回答の正確性を示すものではありません。"


# ------------------------------------------------------------
# 準備: 重いもの（Embeddingモデル）は最初の1回だけ読み込む
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Embeddingモデルを読み込み中…（初回のみ・数十秒かかります）")
def load_model():
    """@st.cache_resource を付けると、画面を操作し直しても読み込み済みのものを使い回せる"""
    return get_model()


# ------------------------------------------------------------
# 1日あたりの質問回数の上限（ネットに公開したときの料金対策。config.DAILY_QUESTION_LIMIT）
# ------------------------------------------------------------
JST = timezone(timedelta(hours=9))
LIMIT_MESSAGE = "本日の質問回数の上限に達しました。日本時間の0時を過ぎると、また質問できるようになります。"


@st.cache_resource
def usage_counter() -> dict:
    """全員で共有する回数のカウンター（@st.cache_resource なので、開いている画面すべてで同じものを使う）
    ※ アプリを再起動すると 0 に戻る"""
    return {"date": None, "count": 0, "lock": threading.Lock()}


def remaining_questions() -> int | None:
    """今日あと何回質問できるか。上限なしなら None"""
    if config.DAILY_QUESTION_LIMIT <= 0:
        return None
    counter = usage_counter()
    today = datetime.now(JST).date()
    with counter["lock"]:
        used = counter["count"] if counter["date"] == today else 0
    return max(config.DAILY_QUESTION_LIMIT - used, 0)


def use_one_question() -> bool:
    """1回分を使う。上限に達していたら使わずに False を返す"""
    if config.DAILY_QUESTION_LIMIT <= 0:
        return True
    counter = usage_counter()
    today = datetime.now(JST).date()
    with counter["lock"]:  # 同時に質問が来ても数え間違えないように
        if counter["date"] != today:  # 日付が変わったら数え直す
            counter["date"], counter["count"] = today, 0
        if counter["count"] >= config.DAILY_QUESTION_LIMIT:
            return False
        counter["count"] += 1
        return True


# ------------------------------------------------------------
# 改善1: グラフの数字の羅列を省略する（画面の表示だけ。データベースの中身は変えない）
# ------------------------------------------------------------
# 数値が「1つだけ」の行（例: 105 / 65.2 / -2.5 / 30% / 2021年度）。グラフの目盛りや棒の上の数値はこの形になる
_SINGLE_NUMBER_LINE = re.compile(r"^[0-9０-９.,．，%％+\-－−△▲~〜]+(年度?|月)?$")
# 目盛りに付く単位の行（例: （兆円） / (%)）
_UNIT_LINE = re.compile(r"^[（(][^（）()]{1,6}[）)]$")
# 数値1つだけの行がこの数以上続いたら、グラフの数字の羅列とみなして省略する
_MIN_NUMBER_LINES = 4


def split_number_runs(text: str) -> list[tuple[str, list[str]]]:
    """
    本文を「ふつうの行」と「省略する数字のかたまり」に分ける。
    戻り値は ("text", [行]) か ("numbers", [省略する行]) の並び。

    省略しないもの（意味のあるデータとして残す）:
      - 数値が2つ以上並ぶ行（例: 12.3 45.6 ← 表の1行の可能性が高い）
      - 文字と数値が混ざった行（例: 製造業 25.3 / 2021年度は105兆円）
      - 図表のタイトルや説明文、「資料：…」の行
    """
    lines = text.split("\n")
    parts: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(lines):
        # ここから「数値1つだけの行・単位の行」がどこまで続くかを数える
        j, numbers = i, 0
        while j < len(lines):
            s = lines[j].strip()
            if _SINGLE_NUMBER_LINE.match(s):
                numbers += 1
            elif not _UNIT_LINE.match(s):
                break
            j += 1
        if numbers >= _MIN_NUMBER_LINES:
            parts.append(("numbers", lines[i:j]))
            i = j
        else:
            if parts and parts[-1][0] == "text":
                parts[-1][1].append(lines[i])
            else:
                parts.append(("text", [lines[i]]))
            i += 1
    return parts


def body_html(text: str) -> str:
    """資料の本文を HTML にする。数字の羅列は「クリックで開く」折りたたみにする"""
    out = []
    for kind, lines in split_number_runs(text):
        body = html.escape("\n".join(lines))  # 資料の文字はそのまま表示する（HTMLとして解釈させない）
        if kind == "text":
            out.append(f'<div class="rag-text">{body}</div>')
        else:
            out.append(
                f'<details class="rag-nums"><summary>📊 グラフ・表の数値 {len(lines)}行を省略'
                f'（クリックで元のデータを表示）</summary><div class="rag-text">{body}</div></details>'
            )
    return "".join(out)


# ------------------------------------------------------------
# 改善2: 回答の [資料N] と参考資料を紐付ける
# ------------------------------------------------------------
_CITATION = re.compile(r"[\[［]資料\s*(\d+)[\]］]")
_markdown = MarkdownIt("commonmark", {"html": False}).enable("table")  # html=False: 回答中のHTMLは文字として表示

# クリックされた [資料N] のリンク先（参考資料）を開いて、そこまで画面を動かす
_CLICK_SCRIPT = """
<script>
if (!window.__ragCitationClick) {
  window.__ragCitationClick = true;
  document.addEventListener("click", (event) => {
    const link = event.target.closest("a.rag-cite");
    if (!link) return;
    const target = document.getElementById(link.getAttribute("href").slice(1));
    if (!target) return;
    event.preventDefault();
    for (let el = target; el; el = el.parentElement) {   // 外側の「参考にした資料」も含めて開く
      if (el.tagName === "DETAILS") el.open = true;
    }
    target.scrollIntoView({behavior: "smooth", block: "start"});
    target.classList.remove("rag-flash"); void target.offsetWidth; target.classList.add("rag-flash");
  });
}
</script>
"""

_STYLE = """
<style>
.rag-answer p:last-child, .rag-answer ul:last-child { margin-bottom: 0; }
.rag-cite { font-weight: 600; text-decoration: none; white-space: nowrap; }
.rag-cite:hover { text-decoration: underline; }
.rag-bad { color: #c0392b; white-space: nowrap; }
.rag-warn { color: #c0392b; font-size: 0.85em; margin-top: 0.4em; }
.rag-sources { border: 1px solid rgba(128,128,128,0.35); border-radius: 0.5rem; padding: 0.4rem 0.8rem; margin-top: 0.8rem; }
.rag-sources > summary { cursor: pointer; padding: 0.2rem 0; }
.rag-help { font-size: 0.85em; opacity: 0.75; margin: 0.3rem 0 0.6rem; }
.rag-src { border-top: 1px solid rgba(128,128,128,0.25); padding: 0.4rem 0; scroll-margin-top: 4rem; }
.rag-src > summary { cursor: pointer; }
.rag-score { font-size: 0.85em; opacity: 0.8; margin-left: 0.5em; }
.rag-badge { font-size: 0.75em; border: 1px solid currentColor; border-radius: 0.6em; padding: 0 0.5em; margin-left: 0.5em; opacity: 0.8; }
.rag-heading { font-size: 0.85em; opacity: 0.75; margin: 0.3rem 0; }
.rag-text { white-space: pre-wrap; font-size: 0.9em; line-height: 1.6; }
.rag-nums { margin: 0.3rem 0; font-size: 0.9em; }
.rag-nums > summary { cursor: pointer; opacity: 0.8; }
.rag-flash { animation: rag-flash 1.6s ease-out; }
@keyframes rag-flash { from { background: rgba(255, 200, 0, 0.35); } to { background: transparent; } }
</style>
"""


def source_id(message_index: int, source_number: int) -> str:
    """参考資料の目印（ID）。会話の何番目の回答の、何番目の資料かで作るので、他の回答と混ざらない"""
    return f"rag-m{message_index}-s{source_number}"


def answer_html(result: RagAnswer, message_index: int) -> tuple[str, set[int]]:
    """回答を HTML にして、[資料N] をリンクに変える。戻り値は (HTML, 引用された資料番号)"""
    cited: set[int] = set()
    invalid = False

    def to_link(match: re.Match) -> str:
        nonlocal invalid
        n = int(match.group(1))
        if 1 <= n <= len(result.sources):  # [資料N] は AI に渡した N 番目の資料（sources[N-1]）
            cited.add(n)
            r = result.sources[n - 1]
            title = html.escape(f"{r.source} p.{r.page_number}")
            return f'<a class="rag-cite" href="#{source_id(message_index, n)}" title="{title}">[資料{n}]</a>'
        invalid = True  # AI が存在しない番号を書いたときはリンクにしない
        return f'<span class="rag-bad">[資料{n}]⚠</span>'

    body = _CITATION.sub(to_link, _markdown.render(result.answer))
    if invalid:
        body += '<div class="rag-warn">⚠ の付いた番号には、該当する参考資料がありません。</div>'
    return f'<div class="rag-answer">{body}</div>', cited


def source_html(r: SearchResult, number: int, message_index: int, cited: bool) -> str:
    """参考資料1件分の HTML"""
    title = html.escape(f"[資料{number}] {r.source} p.{r.page_number}")
    badge = '<span class="rag-badge">回答で引用</span>' if cited else ""
    if r.kind == "figure":  # 案C: AIがグラフを画像から読み取って文章にしたもの
        badge += '<span class="rag-badge">📊 AIがグラフから読み取った内容（数値は目安）</span>'
    heading = f'<div class="rag-heading">{html.escape(r.heading)}</div>' if r.heading else ""
    return (
        f'<details class="rag-src" id="{source_id(message_index, number)}">'
        f'<summary><b>{title}</b><span class="rag-score">関連度スコア：{r.score:.2f}</span>{badge}</summary>'
        f"{heading}{body_html(r.text)}</details>"
    )


def show_answer(result: RagAnswer, message_index: int) -> None:
    """回答と、その根拠にした参考資料を表示する"""
    # 改善4: 資料に答えが無かったときは、決まった文だけを出す（関係の薄い資料を見せても混乱するので出さない）
    # 関連度が低くて回答を作らなかったときも同じ（案内文を出す）
    if result.status == "low_score" or result.answer.strip() == NOT_FOUND_MESSAGE:
        st.markdown(result.answer)
        return

    # 質問を言い換えて検索したときは、何で検索したかを小さく表示する
    if result.search_query:
        st.caption(f"🔎 資料の言葉に言い換えて検索しました：「{result.search_query}」")

    body, cited = answer_html(result, message_index)
    sources = "".join(
        source_html(r, i, message_index, i in cited) for i, r in enumerate(result.sources, start=1)
    )
    st.html(
        _STYLE
        + body
        + f'<details class="rag-sources"><summary>📄 参考にした資料（{len(result.sources)}件）</summary>'
        + f'<div class="rag-help">関連度スコア：{html.escape(SCORE_HELP)}</div>{sources}</details>'
        + _CLICK_SCRIPT,
        unsafe_allow_javascript=True,
    )


# ------------------------------------------------------------
# サイドバー（画面左側）: システムの状態と設定
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 設定")
    top_k = st.slider("参考にする資料の数", min_value=1, max_value=10, value=config.TOP_K,
                      help="多いほど幅広く探せますが、関係の薄い資料も混ざりやすくなります")
    if st.button("会話をリセット"):
        st.session_state.messages = []

    st.divider()
    st.caption(f"保存済みチャンク数: {count()}")
    st.caption(f"回答AI: {config.GEMINI_MODEL}")
    st.caption(f"Embedding: {config.EMBEDDING_MODEL}")
    remaining_box = st.empty()  # 残り回数の表示場所（質問のあとに書き直すため、場所だけ取っておく）


def show_remaining() -> None:
    """サイドバーに、今日の残り質問回数を表示する（上限なしなら何も出さない）"""
    if (left := remaining_questions()) is not None:
        remaining_box.caption(f"本日の残り質問回数: {left} / {config.DAILY_QUESTION_LIMIT}（全員の合計）")


show_remaining()

# ------------------------------------------------------------
# メイン画面
# ------------------------------------------------------------
st.title("🏭 Manufacturing Insight")
st.markdown("**ものづくり白書を活用した出典付きAIナレッジ検索システム**")
st.caption("2024年版ものづくり白書の内容をもとに、AIが質問に答えます。回答の [資料1] などをクリックすると、根拠にした資料が開きます。")

# 取り込み前なら、やり方を案内して止める
if count() == 0:
    st.warning("ベクトルDBが空です。先にターミナルで次のコマンドを実行して、PDFを取り込んでください。")
    st.code(".venv\\Scripts\\python.exe ingest.py")
    st.stop()

load_model()

# 会話の履歴（画面を操作し直しても消えないように session_state に入れる）
if "messages" not in st.session_state:
    st.session_state.messages = []

# これまでの会話を表示する（index は資料の目印を作るのに使う）
for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("result"):
            show_answer(message["result"], index)
        else:
            st.markdown(message["content"])

# 質問の入力欄（画面の一番下）
if question := st.chat_input("質問を入力してください（例: 製造業の人手不足の状況は？）"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not use_one_question():
            # 上限に達したら Gemini を呼ばずに止める（会話の履歴には残さない）
            st.warning(LIMIT_MESSAGE)
            st.session_state.messages.pop()
            st.stop()
        show_remaining()
        try:
            with st.spinner("資料を探して、回答を作っています…"):
                result = answer(question, top_k=top_k)
        except RuntimeError as e:
            # APIキー未設定・Geminiのエラー等。原因を日本語で表示する（会話の履歴には残さない）
            st.error(str(e))
            st.stop()
        show_answer(result, len(st.session_state.messages))  # この回答が履歴に入る位置と同じ番号にする

    st.session_state.messages.append({"role": "assistant", "content": result.answer, "result": result})
