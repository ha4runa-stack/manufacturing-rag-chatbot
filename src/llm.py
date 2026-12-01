"""
Gemini API とのやり取りをまとめたファイル（Step 7）。

- generate(): Geminiに文章（や画像）を送って、返事の文章を受け取る
- 一時的なエラー（回数制限・Gemini側の不調）のときは、少し待って自動で再試行する

回答生成（rag.py）と OCR（ocr.py）の両方から使います。

動作確認:
    .venv\\Scripts\\python.exe -m src.llm
"""
import time

from google import genai
from google.genai import errors, types

from src import config

# 接続（クライアント）は1回だけ作って使い回す
_client = None


def get_client() -> genai.Client:
    """Gemini APIへの接続を用意する（2回目以降は作成済みのものを返す）"""
    global _client
    if _client is None:
        config.check_api_key()  # APIキーが無ければ、わかりやすいメッセージで止める
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def generate(contents, system_instruction: str | None = None) -> str:
    """Geminiに contents（文章、または文章と画像のリスト）を送り、返事の文章を返す。

    system_instruction は「AIの役割やルール」を伝える指示文。
    質問の内容とは分けて渡すと、AIがルールを守りやすくなる。
    """
    generation_config = None
    if system_instruction:
        generation_config = types.GenerateContentConfig(system_instruction=system_instruction)

    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            response = get_client().models.generate_content(
                model=config.GEMINI_MODEL,
                contents=contents,
                config=generation_config,
            )
            return (response.text or "").strip()
        except (errors.ServerError, errors.ClientError) as e:
            # 429 = 回数制限、5xx = Gemini側の一時的な不調 → 再試行する価値がある
            # それ以外（APIキー間違い等）は何度やっても同じなので、すぐ止める
            retryable = isinstance(e, errors.ServerError) or e.code == 429
            if not retryable or attempt == config.MAX_RETRIES:
                raise RuntimeError(f"Gemini APIでエラーが発生しました（{e.code}）: {e.message}") from e
            wait = config.RETRY_WAIT_SECONDS * attempt  # 5秒, 10秒, ... と少しずつ長く待つ
            print(f"    Gemini APIの一時エラー（{e.code}）。{wait}秒後に再試行します…")
            time.sleep(wait)
    return ""  # ここには来ない（念のため）


# ------------------------------------------------------------
# 動作確認用: 簡単な質問を送って、返事が来るかを見る
# ------------------------------------------------------------
if __name__ == "__main__":
    start = time.time()
    reply = generate(
        "RAGとは何かを、初心者向けに1文で説明してください。",
        system_instruction="あなたは丁寧な日本語で答えるアシスタントです。",
    )
    print(f"モデル: {config.GEMINI_MODEL}（{time.time() - start:.1f}秒）")
    print(f"返事: {reply}")
