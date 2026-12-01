"""
文章を「ベクトル（意味を表す数値の並び）」に変換するファイル（Step 5）。

意味が似ている文章ほど、ベクトルも似た値になります。
これを使って「質問と意味が近いチャンク」を探します。

※ 初回はモデル（約1.2GB）が自動でダウンロードされます（2回目以降は不要）。

動作確認:
    .venv\\Scripts\\python.exe -m src.embedder
"""
import warnings

from src import config

# モデルは読み込みに時間がかかるので、1回だけ読み込んで使い回す
_model = None


def get_model():
    """Embeddingモデルを読み込む（2回目以降は読み込み済みのものを返す）"""
    global _model
    if _model is None:
        warnings.filterwarnings("ignore")  # 動作に影響しないお知らせを隠す
        from sentence_transformers import SentenceTransformer  # 読み込みが重いのでここで import

        print(f"Embeddingモデルを読み込み中…（{config.EMBEDDING_MODEL}）")
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
        # 1チャンクは最大600文字程度なので、長さの上限を決めてメモリを節約する
        _model.max_seq_length = 1024
    return _model


def embed_documents(texts: list[str], show_progress: bool = True) -> list[list[float]]:
    """資料（チャンク）の文章のリストを、ベクトルのリストに変換する"""
    vectors = get_model().encode(
        [config.EMBEDDING_DOCUMENT_PREFIX + t for t in texts],
        batch_size=config.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,  # 長さを1にそろえる → 「向き」だけで似ているかを比べられる
        show_progress_bar=show_progress,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """質問の文章を1つ、ベクトルに変換する"""
    vector = get_model().encode(
        config.EMBEDDING_QUERY_PREFIX + text,
        normalize_embeddings=True,
    )
    return vector.tolist()


# ------------------------------------------------------------
# 動作確認用: 意味が近い文章ほど「似ている度」が高くなるかを見る
# ------------------------------------------------------------
if __name__ == "__main__":
    import time

    question = "機械が急に止まったときはどうすればいい？"
    documents = [
        "装置が異常停止した場合は、非常停止ボタンを押して責任者に連絡する。",  # 意味が近い
        "主電源スイッチをONにして、異常ランプが消えていることを確認する。",    # 少し関係あり
        "2023年の製造業の営業利益は前年から増加した。",                        # 無関係
    ]

    start = time.time()
    q = embed_query(question)
    docs = embed_documents(documents, show_progress=False)
    print(f"変換にかかった時間: {time.time() - start:.1f}秒（モデル読み込み込み）")
    print(f"ベクトルの長さ: {len(q)}個の数値")
    print(f"ベクトルの最初の5つ: {[round(v, 3) for v in q[:5]]}\n")

    print(f"質問: {question}")
    for doc, d in zip(documents, docs):
        # 長さ1にそろえたベクトル同士は、掛け算して足すだけで「似ている度」になる（1に近いほど似ている）
        similarity = sum(a * b for a, b in zip(q, d))
        print(f"  似ている度 {similarity:.3f} | {doc}")
