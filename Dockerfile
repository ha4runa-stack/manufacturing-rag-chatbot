# ============================================================
# Manufacturing Knowledge Assistant の Docker イメージ
#
# 中身: Python + ライブラリ + Embeddingモデル + 取り込み済みのベクトルDB + チャット画面
# ※ PDFの取り込み（ingest.py）は手元で済ませておき、できあがった data/chroma_db を同梱する
#    （コンテナの中で取り込みをすると、Embeddingに十数分・OCRやグラフ読み取りにAPI料金がかかるため）
# ※ APIキーはイメージに入れない。起動するときに環境変数 GEMINI_API_KEY で渡す
# ============================================================
FROM python:3.13-slim

# Python の出力をすぐ表示する／.pyc を作らない／Hugging Face のモデル置き場を決めておく
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

# Hugging Face Spaces の決まりに合わせて、管理者ではない一般ユーザー（ID 1000）で動かす
RUN useradd -m -u 1000 user
WORKDIR /app
# /app の持ち主を最初から一般ユーザーにしておく
# （あとで chown -R すると、中のファイルが丸ごと複製されてイメージが約1.3GB大きくなるため）
RUN chown user:user /app

# ① PyTorch は CPU 版を先に入れる（普通に入れると GPU 用の数GBの部品まで入ってしまう）
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# ② その他のライブラリ（requirements.txt が変わらなければ、次回のビルドはここまで使い回される）
COPY requirements.txt .
RUN pip install -r requirements.txt

# Streamlit の画面は「英語のページ」(lang="en") と宣言されているため、ブラウザの自動翻訳が
# 日本語の質問まで訳し直してしまう（例: 技能五輪 → スキル五輪）。
# → 「日本語のページ・翻訳しない」に書き換える。書き換えに失敗したらビルドを止める
RUN f=$(python -c "import streamlit, os; print(os.path.join(os.path.dirname(streamlit.__file__), 'static', 'index.html'))") \
    && sed -i 's|<html lang="en">|<html lang="ja" translate="no">|; s|<head>|<head><meta name="google" content="notranslate">|' "$f" \
    && grep -q 'lang="ja" translate="no"' "$f" && grep -q 'content="notranslate"' "$f"

# ここから先は一般ユーザーとして実行する（作られるファイルも最初から一般ユーザーの持ち物になる）
USER user

# ③ Embeddingモデル（約1.2GB）をビルドのときに取得しておく → 起動のたびにダウンロードしなくて済む
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('cl-nagoya/ruri-v3-310m', device='cpu')"

# ④ プログラムと取り込み済みのベクトルDB（--chown で、コピーするときに持ち主を一般ユーザーにする）
COPY --chown=user:user src/ src/
COPY --chown=user:user app.py .
COPY --chown=user:user data/chroma_db/ data/chroma_db/

EXPOSE 8501

# 動いているかの確認（Streamlit の死活確認用URL）
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
