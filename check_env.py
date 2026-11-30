r"""
環境構築（Step 0）が正しくできているかを確認するスクリプト。

使い方:
    .venv\Scripts\python.exe check_env.py

各ライブラリを1つずつ読み込み（import）、成功/失敗を表示します。
"""
import importlib
import os
import warnings

# 動作に影響しない警告（非推奨のお知らせ等）は表示しない
warnings.filterwarnings("ignore")

# (表示名, import するモジュール名, 用途)
LIBRARIES = [
    ("PyMuPDF", "pymupdf", "PDF読み込み"),
    ("Sentence Transformers", "sentence_transformers", "Embedding"),
    ("ChromaDB", "chromadb", "ベクトルDB"),
    ("Google GenAI", "google.genai", "Gemini API"),
    ("Streamlit", "streamlit", "UI"),
    ("python-dotenv", "dotenv", "APIキー読み込み"),
]


def check_libraries() -> bool:
    """全ライブラリを import して、全部成功したら True を返す"""
    all_ok = True
    for name, module, purpose in LIBRARIES:
        try:
            importlib.import_module(module)
            print(f"  [OK]   {name:<22} ({purpose})")
        except Exception as e:  # DLLブロック等 ImportError 以外も拾う
            print(f"  [NG]   {name:<22} ({purpose}) -> {type(e).__name__}: {e}")
            all_ok = False
    return all_ok


def check_api_key() -> bool:
    """.env に GEMINI_API_KEY が設定されているかを確認する（キーの中身は表示しない）"""
    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("GEMINI_API_KEY", "")
    if not key or key.startswith("ここに"):
        print("  [NG]   GEMINI_API_KEY が未設定です（.env.example をコピーして .env を作成）")
        return False
    print("  [OK]   GEMINI_API_KEY が設定されています")
    return True


if __name__ == "__main__":
    print("■ ライブラリの確認")
    libs_ok = check_libraries()
    print("\n■ APIキーの確認")
    key_ok = check_api_key()
    print("\n" + ("[完了] 環境構築は完了です！" if libs_ok and key_ok else "[要対応] 上の [NG] を解消してください"))
