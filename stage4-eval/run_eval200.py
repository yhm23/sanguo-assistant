#!/usr/bin/env python3
"""200 道留出题正式评测：原模型组 + 混合 RAG 组，一次跑完。

- 贪心解码，与开发集 20 题同一设置，保证可比
- 每题答案增量写入 jsonl，中断可续跑（已答题目自动跳过）
- RAG 组记录检索出处，方便区分检索漏召回 / 模型没用好
用法：python run_eval200_20261229.py   （eval200.jsonl 放同目录）
"""
import json
import os
import time
from collections import Counter

from hybrid_search import HybridSearch

MODEL_DIR = os.path.expanduser("~/models/Qwen3-4B-Instruct-2507")
BASE_OUT = "eval200_base_answers.jsonl"
RAG_OUT = "eval200_rag_answers.jsonl"
MAX_NEW = 320

SYSTEM_RAG = (
    "你是一个《三国演义》知识助手。下面会给你若干原文片段，每段标注了出自第几回。"
    "回答规则：1）优先依据原文片段作答，并标注出自第几回；"
    "2）涉及演义与史实区别时，明确区分；史实部分片段里没有的，可以用你的知识补充并注明是史实；"
    "3）原文片段没有记载、你也不确定的，明确说原文未载，不要编造。"
    "回答简洁准确。"
)
SYSTEM_BASE = (
    "你是一个《三国演义》知识助手。回答时标注出自第几回；"
    "涉及演义与史实区别时明确区分；不确定的明确说原文未载，不要编造。回答简洁准确。"
)


def load_done(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}


def retrieve(searcher, query, top_k=4, per_chapter_max=2):
    picked, counts = [], Counter()
    for score, doc in searcher.search(query, top_k=20):
        if counts[doc["chapter"]] >= per_chapter_max:
            continue
        picked.append((score, doc))
        counts[doc["chapter"]] += 1
        if len(picked) >= top_k:
            break
    return picked


def main():
    questions = [json.loads(l) for l in open("eval200.jsonl", encoding="utf-8")]
    print(f"留出题 {len(questions)} 道")
    searcher = HybridSearch()
    print(f"混合检索就绪：{len(searcher.docs)} 块")

    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_DIR, max_seq_length=4096, load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print("模型加载完成，显存占用(GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))

    def ask(system, user):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()

    for group, out_path in [("base", BASE_OUT), ("rag", RAG_OUT)]:
        done = load_done(out_path)
        todo = [q for q in questions if q["id"] not in done]
        print(f"\n=== {group} 组：已完成 {len(done)}，待跑 {len(todo)} ===")
        with open(out_path, "a", encoding="utf-8") as f:
            for n, q in enumerate(todo, 1):
                t1 = time.time()
                if group == "rag":
                    hits = retrieve(searcher, q["question"])
                    passages = "\n\n".join(
                        f"【第{d['chapter']}回 {d['title']}】\n{d['text']}"
                        for _, d in hits)
                    answer = ask(SYSTEM_RAG,
                                 f"原文片段：\n{passages}\n\n问题：{q['question']}")
                    sources = [d["chapter"] for _, d in hits]
                else:
                    answer = ask(SYSTEM_BASE, q["question"])
                    sources = []
                rec = {"id": q["id"], "category": q["category"],
                       "question": q["question"], "answer": answer,
                       "sources": sources,
                       "seconds": round(time.time() - t1, 1)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{group} {n}/{len(todo)}] id={q['id']} "
                      f"{q['question'][:30]}... ({rec['seconds']}s)")

    print("\n全部完成：", BASE_OUT, RAG_OUT)


if __name__ == "__main__":
    main()
