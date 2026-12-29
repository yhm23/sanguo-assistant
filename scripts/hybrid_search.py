#!/usr/bin/env python3
"""混合检索：BM25（关键词）+ 向量（语义）+ 别名词典，RRF 融合排序。

为什么三件套：
- BM25 对人名地名等精确词最稳，但怕用词不一致（长坂坡 vs 原文长阪坡）。
- 向量检索懂语义（空城计 ≈ 武侯弹琴退仲达），但精确词不如 BM25。
- 别名词典做查询扩展：孔明=诸葛亮、玄德=刘备、长坂坡=长阪坡，
  把用户问法翻译成原文用词，两路检索都受益。
- RRF（倒数排名融合）：两路结果按名次倒数相加，不用调分数权重。

用法：
  python hybrid_search.py build          # 首次建向量索引（下载 embedding 模型后）
  python hybrid_search.py "长坂坡一战中赵云做了什么"
"""
import json
import os
import sys

import numpy as np

from bm25_search import BM25

EMBED_MODEL = os.path.expanduser("~/models/bge-small-zh-v1.5")
INDEX_FILE = "corpus/embeddings.npy"

# 别名词典：键是用户可能的问法，值是原文里的等价说法（查询扩展用）
ALIASES = {
    "长坂坡": ["长阪坡", "长阪桥"],
    "诸葛亮": ["孔明", "卧龙"],
    "孔明": ["诸葛亮"],
    "刘备": ["玄德", "刘皇叔"],
    "玄德": ["刘备"],
    "关羽": ["云长", "关公"],
    "云长": ["关羽"],
    "张飞": ["翼德"],
    "曹操": ["孟德", "曹孟德"],
    "赵云": ["子龙", "赵子龙"],
    "周瑜": ["公瑾"],
    "庞统": ["士元", "凤雏"],
    "孙权": ["仲谋"],
    "吕布": ["奉先", "吕奉先"],
    "空城计": ["弹琴退仲达", "武侯弹琴"],
    "草船借箭": ["借箭", "十万枝箭"],
    "三英战吕布": ["三英战吕布", "虎牢关"],
    "水淹七军": ["放水渰七军", "水渰七军"],
    "夷陵之战": ["猇亭", "火烧连营", "陆逊营烧七百里"],
    "官渡之战": ["战官渡", "劫乌巢"],
    "赤壁之战": ["火烧赤壁", "三江口周瑜纵火"],
}


def expand_query(query):
    extra = []
    for key, values in ALIASES.items():
        if key in query:
            extra.extend(values)
    return query + " " + " ".join(extra) if extra else query


def load_docs():
    return [json.loads(l) for l in open("corpus/chunks.jsonl", encoding="utf-8")]


def build_index():
    from sentence_transformers import SentenceTransformer

    docs = load_docs()
    model = SentenceTransformer(EMBED_MODEL)
    texts = [f"第{d['chapter']}回 {d['title']} {d['text']}" for d in docs]
    emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True)
    np.save(INDEX_FILE, emb)
    print(f"索引完成：{len(docs)} 块，向量维度 {emb.shape[1]}，存到 {INDEX_FILE}")


class HybridSearch:
    def __init__(self):
        self.docs = load_docs()
        self.bm25 = BM25(self.docs)
        self.embeddings = np.load(INDEX_FILE)
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(EMBED_MODEL)

    def search(self, query, top_k=5):
        expanded = expand_query(query)
        # 路 1：BM25（用扩展后的查询）
        bm25_hits = self.bm25.search(expanded, top_k=20)
        bm25_rank = {doc["chunk_id"]: r for r, (_, doc) in enumerate(bm25_hits)}
        # 路 2：向量（原查询，语义匹配不需要扩展）
        q_emb = self.encoder.encode([query], normalize_embeddings=True)[0]
        sims = self.embeddings @ q_emb
        vec_order = np.argsort(-sims)[:20]
        vec_rank = {self.docs[i]["chunk_id"]: r for r, i in enumerate(vec_order)}
        # RRF 融合：名次越靠前贡献越大，两路都上榜的块自然胜出
        fused = {}
        for cid, r in bm25_rank.items():
            fused[cid] = fused.get(cid, 0) + 1 / (60 + r)
        for cid, r in vec_rank.items():
            fused[cid] = fused.get(cid, 0) + 1 / (60 + r)
        by_id = {d["chunk_id"]: d for d in self.docs}
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        return [(score, by_id[cid]) for cid, score in ranked]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_index()
        return
    query = sys.argv[1] if len(sys.argv) > 1 else "长坂坡一战中赵云和张飞各自做了什么"
    hs = HybridSearch()
    print(f"查询：{query}\n扩展：{expand_query(query)}\n")
    for score, doc in hs.search(query):
        print(f"[{score:.4f}] 第{doc['chapter']}回 {doc['title']} ({doc['chunk_id']})")
        print(doc["text"][:160].replace("\n", " ") + "...\n")


if __name__ == "__main__":
    main()
