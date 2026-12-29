#!/usr/bin/env python3
"""把 120 回原文切成检索用的片段（chunk）。

设计：
- 先剥掉每回开头的维基文库导航行（目录/上一回/下一回）。
- 按段落切：逐段累积到约 500 字成一块，块与块之间重叠约 100 字，
  避免关键情节正好被切口劈成两半、哪块都答不全。
- 每块带元数据：回数、回目名、块序号。引用标注就靠它。
输出：corpus/chunks.jsonl
"""
import json
import re

CHUNK_SIZE = 500
OVERLAP = 100


def strip_nav(text):
    """去掉维基文库的页眉导航和页脚版权声明，只留正文。
    页眉：'目录 三国演义 ◀上一回 第X回 ... 下一回▶'（箭头字符各页不一，
    所以用正则匹配到'下一回'后任意一个字符为止，不写死箭头）。
    页脚：'◀上一回 下一回▶ 三国演义此作品在全世界都属于公有领域...'"""
    text = re.sub(r"^.*?下一回.", "", text, count=1, flags=re.S)
    text = re.sub(r"◀上一回.*$", "", text, flags=re.S)
    text = re.sub(r"此作品在全世界都属于公有领域.*$", "", text, flags=re.S)
    return text.strip()


def chunk_chapter(text):
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > CHUNK_SIZE and current:
            chunks.append(current)
            current = current[-OVERLAP:] + para
        else:
            current = current + "\n" + para if current else para
        # 单段超长时硬切，保证每块不失控
        while len(current) > CHUNK_SIZE * 2:
            chunks.append(current[:CHUNK_SIZE])
            current = current[CHUNK_SIZE - OVERLAP:]
    if current.strip():
        chunks.append(current)
    return chunks


def main():
    chapters = [json.loads(l) for l in open("corpus/chapters.jsonl", encoding="utf-8")]
    total = 0
    with open("corpus/chunks.jsonl", "w", encoding="utf-8") as f:
        for ch in chapters:
            text = strip_nav(ch["text"])
            for idx, piece in enumerate(chunk_chapter(text)):
                f.write(json.dumps({
                    "chunk_id": f"ch{ch['chapter']:03d}-{idx:02d}",
                    "chapter": ch["chapter"],
                    "title": ch["title"],
                    "text": piece,
                }, ensure_ascii=False) + "\n")
                total += 1
    print(f"完成：{len(chapters)} 回切成 {total} 块，写入 corpus/chunks.jsonl")
    print(f"平均每块约 {sum(len(json.loads(l)['text']) for l in open('corpus/chunks.jsonl', encoding='utf-8')) // total} 字")


if __name__ == "__main__":
    main()
