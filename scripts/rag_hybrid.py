#!/usr/bin/env python3
"""四组对比第二组：只 RAG、未微调，同一套 20 题。

流程：混合检索 top 块（同回最多 2 块去重）→ 拼进提示词 →
原模型贪心解码作答。结果存 rag_hybrid_answers.md，含每题检索到的出处，
方便打分时区分「检索没召回」还是「模型没用好」。
"""
import json
import os
import time
from collections import Counter

from hybrid_search import HybridSearch

MODEL_DIR = os.path.expanduser("~/models/Qwen3-4B-Instruct-2507")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rag_hybrid_answers.md")

QUESTIONS = [
    "《三国演义》桃园三结义的是哪三个人？发生在第几回？",
    "温酒斩华雄的是谁？这是演义情节还是史实？",
    "三英战吕布中，刘备、关羽、张飞是按什么顺序出战的？",
    "王允的连环计是怎么利用貂蝉离间董卓和吕布的？",
    "曹操行刺董卓失败后，是怎么脱身的？",
    "官渡之战中，许攸投奔曹操后献了什么计？",
    "三顾茅庐和隆中对分别发生在第几回？隆中对的核心战略是什么？",
    "草船借箭是谁的主意？历史上真有这件事吗？",
    "赤壁之战中，献连环计让曹操把战船连起来的是谁？黄盖诈降又是怎么回事？",
    "长坂坡一战中，赵云和张飞各自做了什么？",
    "义释严颜的是谁？严颜为什么被释放后愿意归降？",
    "关羽刮骨疗毒时，为他治伤的是谁？这件事在历史上成立吗？",
    "水淹七军中，关羽擒获和斩杀的曹军将领分别是谁？",
    "夷陵之战中，陆逊是怎么打败刘备的？",
    "诸葛亮七擒孟获，为什么擒了又放、反复七次？",
    "空城计是诸葛亮用的吗？演义和史实分别是怎么记载的？",
    "诸葛亮为什么挥泪斩马谡？马谡犯了什么错？",
    "《三国演义》最后一回的回目名是什么？全书以什么事件收尾？",
    "貂蝉在《三国演义》中的最终结局，原文明确交代了吗？如果没有，请直说。",
    "《三国演义》里诸葛亮发明过火枪吗？原文有没有记载？如果没有，请直说。",
]

SYSTEM = (
    "你是一个《三国演义》知识助手。下面会给你若干原文片段，每段标注了出自第几回。"
    "回答规则：1）优先依据原文片段作答，并标注出自第几回；"
    "2）涉及演义与史实区别时，明确区分；史实部分片段里没有的，可以用你的知识补充并注明是史实；"
    "3）原文片段没有记载、你也不确定的，明确说原文未载，不要编造。"
    "回答简洁准确。"
)


def retrieve(searcher, query, top_k=4, per_chapter_max=2):
    """检索并去重：同一回最多取 per_chapter_max 块，避免同回霸榜。"""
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
    searcher = HybridSearch()
    print(f"混合检索就绪：{len(searcher.docs)} 块")

    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_DIR, max_seq_length=4096, load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print("模型加载完成，显存占用(GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))

    lines = [
        "# RAG 版答案（原模型 + 混合检索，未微调）",
        "",
        f"- 日期：{time.strftime('%Y-%m-%d %H:%M')}",
        "- 解码：贪心（do_sample=False），max_new_tokens=320，每题检索 4 块（同回最多 2 块）",
        "",
    ]
    for i, q in enumerate(QUESTIONS, 1):
        hits = retrieve(searcher, q)
        passages = "\n\n".join(
            f"【第{doc['chapter']}回 {doc['title']}】\n{doc['text']}" for _, doc in hits
        )
        user = f"原文片段：\n{passages}\n\n问题：{q}"
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=320, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        dt = time.time() - t1
        sources = "、".join(f"第{doc['chapter']}回({score:.1f})" for score, doc in hits)
        print(f"\n[{i}/20] {q}\n检索：{sources}\n{answer}\n（{dt:.1f} 秒）")
        lines += [f"## {i}. {q}", "", f"检索出处：{sources}", "", answer, "",
                  f"（生成用时 {dt:.1f} 秒）", ""]
        with open(OUT, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    print(f"\n全部完成，答案已存到 {OUT}")


if __name__ == "__main__":
    main()
