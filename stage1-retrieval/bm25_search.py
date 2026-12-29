#!/usr/bin/env python3
"""手写 BM25 关键词检索（不用现成库，面试能讲清原理）。

中文分词：用字符二元组（bigram），如「草船借箭」→ 草船/船借/借箭。
不依赖分词词典，对人名地名这种专有名词反而稳。
BM25 核心思想：一个词在某块里出现越多越相关，但在全书到处都出现的
词（如「曹操」）区分度低、权重自动降；短块里命中比长块里命中更值钱。

用法：python bm25_search.py "草船借箭是谁的主意"
"""
import json
import math
import re
import sys
from collections import Counter

K1 = 1.5   # 词频饱和速度
B = 0.75   # 块长度归一化强度


# 提问套话的二元组：几乎每回都有「是谁/不知」之类，不滤掉会淹没真关键词。
# 实测：「草船借箭是谁的主意」不滤停用词时，第 46 回被挤出前五。
STOP_BIGRAMS = {
    "是谁", "谁的", "的主", "主意", "什么", "怎么", "为何", "为什么",
    "哪一", "哪个", "哪位", "几回", "第几", "是否", "有没有", "请问",
    "不知", "未知", "且听", "下文", "分解", "正是",
}


def tokenize(text):
    chars = re.findall(r"[一-鿿]", text)
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def tokenize_query(text):
    return [t for t in tokenize(text) if t not in STOP_BIGRAMS]


class BM25:
    def __init__(self, docs):
        self.docs = docs
        # 回目名是高度浓缩的主题词，重复计入 3 次做标题加权：
        # 「孔明借箭」在回目里，问借箭时第 46 回应优先。
        self.doc_tokens = [tokenize(d["title"]) * 3 + tokenize(d["text"]) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(t) for t in self.doc_tokens]

    def search(self, query, top_k=5):
        q_tokens = tokenize_query(query)
        scores = []
        for i in range(len(self.docs)):
            score = 0.0
            for t in q_tokens:
                if t not in self.tf[i]:
                    continue
                tf = self.tf[i][t]
                norm = 1 - B + B * self.doc_len[i] / self.avg_len
                score += self.idf.get(t, 0) * tf * (K1 + 1) / (tf + K1 * norm)
            if score > 0:
                scores.append((score, i))
        scores.sort(reverse=True)
        return [(s, self.docs[i]) for s, i in scores[:top_k]]


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "草船借箭是谁的主意"
    docs = [json.loads(l) for l in open("corpus/chunks.jsonl", encoding="utf-8")]
    bm25 = BM25(docs)
    print(f"查询：{query}\n")
    for score, doc in bm25.search(query):
        print(f"[{score:.2f}] 第{doc['chapter']}回 {doc['title']} ({doc['chunk_id']})")
        print(doc["text"][:160].replace("\n", " ") + "...\n")


if __name__ == "__main__":
    main()
