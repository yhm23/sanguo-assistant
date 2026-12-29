#!/usr/bin/env python3
"""SFT 数据校验 v2：金标 30 条和后续批量数据都跑这一版。

检查：字段、类别配比与子类型配平、重复问题、答案标回目且回目与
相关片段一致、拒答双句式（真无据/片段无据）、片段 4 段含干扰段、
答案引文必须能在片段中逐字找到、与 eval200 留出题及开发集 20 题
撞题（相似度过高判错误，疑似同事件换角度标警告人工复核）。

用法：python check_sft_data_v2_20261229.py <数据.jsonl> [eval200_v2.jsonl]
草稿（未填片段）也能跑，片段相关检查自动跳过并提示。
"""
import difflib
import json
import pathlib
import re
import sys
from collections import Counter

CATEGORIES = {"relation", "event", "distinction", "timeline", "refusal"}
DEV20 = [
    "桃园三结义的是哪三个人", "温酒斩华雄的是谁", "三英战吕布顺序",
    "王允连环计离间董卓吕布", "曹操行刺董卓脱身", "许攸投曹操献计",
    "三顾茅庐隆中对", "草船借箭是谁的主意", "赤壁连环计黄盖诈降",
    "长坂坡赵云张飞", "义释严颜", "刮骨疗毒华佗", "水淹七军擒获斩杀",
    "夷陵陆逊打败刘备", "七擒孟获为什么放", "空城计演义史实",
    "挥泪斩马谡为什么斩", "最后一回回目", "貂蝉最终结局", "诸葛亮火枪",
]
REFUSAL_ANSWER = {
    "true_unrecorded": "原文未载此事。",
    "fragment_unrecorded": "所给原文片段未载此事，我不能据此作答。",
}


TEMPLATES = ["哪个在前", "是史实吗", "演义和史实分别怎么说", "原文有写吗",
             "原文里写了吗", "原文有交代吗", "叫什么名字", "字什么",
             "是谁", "怎么回事", "为什么", "分别"]


def norm(q):
    # 先剥掉问句模板再比相似度，否则「X字什么」类题会互相误报撞题；
    # 真正要防的是同一实体同一事实的改写。
    for t in TEMPLATES:
        q = q.replace(t, "")
    return re.sub(r"[？?，。、：:；;「」『』《》\s]", "", q)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sft_gold30_draft_20261229.jsonl"
    eval_path = sys.argv[2] if len(sys.argv) > 2 else None
    rows = [json.loads(l) for l in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    errors, warnings = [], []

    eval_questions = list(DEV20)
    if eval_path and pathlib.Path(eval_path).exists():
        eval_questions += [json.loads(l)["question"]
                           for l in pathlib.Path(eval_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"撞题对照：开发集 20 题 + {eval_path} 共 {len(eval_questions)} 题")
    else:
        warnings.append("没给 eval200 文件，只对照了开发集 20 题，正式入库前必须带 eval200_v2 再跑一遍")

    seen = {}
    for r in rows:
        tag = r.get("id", "?")
        for f in ("id", "category", "subtype", "question", "answer", "source_type", "must_refuse"):
            if f not in r:
                errors.append(f"{tag} 缺字段 {f}")
        if r.get("category") not in CATEGORIES:
            errors.append(f"{tag} 类别不合法 {r.get('category')}")
        q = r.get("question", "")
        if q in seen:
            errors.append(f"{tag} 问题与 {seen[q]} 重复")
        seen[q] = tag
        for eq in eval_questions:
            ratio = difflib.SequenceMatcher(None, norm(q), norm(eq)).ratio()
            if ratio > 0.75:
                errors.append(f"{tag} 疑似撞评测题（相似度 {ratio:.2f}）：{eq}")
            elif ratio > 0.6:
                warnings.append(f"{tag} 与评测题相近（{ratio:.2f}），人工确认非改写：{eq}")

        answer = r.get("answer", "")
        passages = r.get("passages")
        if r.get("must_refuse"):
            want = REFUSAL_ANSWER.get(r.get("subtype"))
            if want and answer != want:
                errors.append(f"{tag} 拒答句式应为「{want}」，实际「{answer}」")
            if passages and any(p["is_relevant"] for p in passages):
                errors.append(f"{tag} 拒答样本不应有相关段")
        else:
            chapters = [int(x) for x in re.findall(r"第\s*(\d+)\s*回", answer)]
            if not chapters:
                errors.append(f"{tag} 答案没标注回目")
            if len(answer) > 320:
                warnings.append(f"{tag} 答案 {len(answer)} 字偏长，小心截断")
            if passages:
                rel_chapters = {p["chapter"] for p in passages if p["is_relevant"]}
                if not rel_chapters:
                    errors.append(f"{tag} 非拒答样本没有相关段")
                for ch in chapters:
                    if ch not in rel_chapters:
                        errors.append(f"{tag} 答案标第{ch}回，但相关段只有 {sorted(rel_chapters)}")
                # 引文红线：答案中引号内文字必须能在片段里逐字找到
                joined = "".join(p["text"] for p in passages)
                for quote in re.findall(r"[「『]([^」』]{4,})[」』]", answer):
                    if quote not in joined:
                        errors.append(f"{tag} 引文在片段中找不到：{quote}")
        if passages is not None:
            if len(passages) != 4:
                warnings.append(f"{tag} 片段 {len(passages)} 段，推理时是 4 段")
            if passages and all(p["is_relevant"] for p in passages):
                warnings.append(f"{tag} 没有干扰段")

    counts = Counter(r.get("category") for r in rows)
    print(f"共 {len(rows)} 条，类别分布：{dict(counts)}")
    if len(rows) == 30 and set(counts.values()) != {6}:
        warnings.append("金标 30 条应五类各 6 条")
    dist = Counter(r.get("subtype") for r in rows if r.get("category") == "distinction")
    ref = Counter(r.get("subtype") for r in rows if r.get("category") == "refusal")
    print(f"辨析子类型：{dict(dist)}；拒答子类型：{dict(ref)}")
    if dist and abs(dist.get("fictional", 0) - dist.get("historical", 0)) > 1:
        warnings.append("辨析类虚构/属实不配平，模型会学成默认一侧")
    if ref and abs(ref.get("true_unrecorded", 0) - ref.get("fragment_unrecorded", 0)) > 1:
        warnings.append("拒答类真无据/片段无据不配平")
    if any("passages" not in r for r in rows):
        print("ℹ️ 这是未填片段的草稿，片段检查已跳过；填完再跑一遍完整版")

    for w in warnings:
        print("⚠️", w)
    for e in errors:
        print("❌", e)
    print(f"验收：{len(errors)} 个错误，{len(warnings)} 个警告")
    print("通过 ✅" if not errors else "未通过，先修错误 ❌")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
