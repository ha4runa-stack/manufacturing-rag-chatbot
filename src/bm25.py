"""
キーワード検索（BM25）を自分で実装したファイル。

■ BM25 とは
  「質問に出てくる言葉が、どれだけ資料に含まれているか」で点数をつける、昔からある検索方法です。
  次の3つを考えて点数を決めます。
    1. 言葉が資料の中に何回出てくるか（多いほど高い。ただし増えるほど伸びは小さくなる）
    2. その言葉がどれだけ珍しいか（「製造業」のようにどこにでも出る言葉は低く、「GXダッシュボード」のような珍しい言葉は高い）
    3. 資料の長さ（長い資料は言葉が多く出やすいので、その分を割り引く）

■ 日本語の区切り方
  日本語は英語と違って単語の間にスペースがありません。
  そこで「2文字ずつずらして区切る（bi-gram）」方法を使います。
    例: 「技能五輪」→「技能」「能五」「五輪」
  辞書を使わないので、専門用語や新しい言葉でも取りこぼしにくいのが長所です。

ベクトル検索（意味の近さ）が苦手な「固有名詞・数字・専門用語」に強いのが特徴です。

動作確認:
    .venv\\Scripts\\python.exe -m src.bm25 "技能五輪国際大会の年齢制限"
"""
import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass

from src import config

# 区切りに使う文字（句読点・記号など。文字と数字以外すべて）
_NOT_WORD = re.compile(r"[^\w]+")


def tokenize(text: str) -> list[str]:
    """文章を「2文字ずつの言葉（bi-gram）」のリストにする"""
    # 全角・半角をそろえ（ＡＢＣ→ABC、１２３→123）、英字は小文字にする
    text = unicodedata.normalize("NFKC", text).lower()
    # PDFの改行やスペースは単語の途中にも入るので、先に消してつなげる
    text = re.sub(r"\s+", "", text)
    tokens = []
    # 句読点や記号のところで区切り、それぞれの部分を2文字ずつに分ける
    for part in _NOT_WORD.split(text.replace("_", " ")):
        if len(part) == 1:
            tokens.append(part)  # 1文字だけの部分はそのまま
        else:
            tokens.extend(part[i:i + 2] for i in range(len(part) - 1))
    return tokens


@dataclass
class BM25Hit:
    """BM25の検索結果1件分"""

    index: int    # 何番目の資料か（BM25Index を作ったときの順番）
    score: float  # BM25の点数（大きいほど質問の言葉が多く含まれる。上限はない）


class BM25Index:
    """BM25 で検索するための「索引」"""

    def __init__(self, texts: list[str], k1: float = config.BM25_K1, b: float = config.BM25_B):
        self.k1 = k1  # 言葉の出現回数をどれだけ重視するか（大きいほど回数が効く）
        self.b = b    # 資料の長さでどれだけ割り引くか（0=割り引かない、1=しっかり割り引く）

        # 資料ごとに「どの言葉が何回出てくるか」を数えておく
        self.term_counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.n_docs = len(texts)
        self.avg_length = sum(self.lengths) / self.n_docs if self.n_docs else 0

        # 言葉ごとに「いくつの資料に出てくるか」を数え、珍しさ（IDF）を計算しておく
        doc_freq = Counter()
        for counts in self.term_counts:
            doc_freq.update(counts.keys())
        self.idf = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int = config.TOP_K) -> list[BM25Hit]:
        """質問の言葉を多く含む資料を、点数の高い順に top_k 件返す"""
        query_terms = [t for t in set(tokenize(query)) if t in self.idf]
        if not query_terms:
            return []

        hits = []
        for i, counts in enumerate(self.term_counts):
            # 資料が長いほど割り引く量（長さが平均ならちょうど1）
            length_norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)  # この資料に言葉が出てくる回数
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + length_norm)
            if score > 0:
                hits.append(BM25Hit(index=i, score=score))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


# ------------------------------------------------------------
# 動作確認用
# ------------------------------------------------------------
if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "技能五輪国際大会の年齢制限"
    print(f"区切った結果: {tokenize(query)}\n")

    docs = [
        "技能五輪国際大会は、22歳以下の青年技能者が参加する大会です。",
        "製造業の人手不足は深刻で、技能の継承が課題になっている。",
        "GXダッシュボードは、脱炭素の取り組みを見える化する仕組み。",
    ]
    index = BM25Index(docs)
    for hit in index.search(query):
        print(f"  {hit.score:.2f}  {docs[hit.index]}")
