#!/usr/bin/env python3
"""从维基文库抓取《三国演义》毛宗岗本 120 回原文。

底本：维基文库「三國演義」（毛纶、毛宗岗评改本），原文为公共领域，
维基文库转录文本为 CC BY-SA，项目发布时需署名来源。
输出：corpus/chapters.jsonl，每行一回：
  {"chapter": 1, "title": "宴桃园豪杰三结义 斩黄巾英雄首立功",
   "text_original": "繁体原文...", "text": "简体版（装了 opencc 才有，否则同原文）"}
"""
import json
import os
import time
import urllib.parse
import urllib.request

API = "https://zh.wikisource.org/w/api.php"
UA = {"User-Agent": "sanguo-assistant-corpus/0.1 (personal research project)"}

try:
    from opencc import OpenCC

    cc = OpenCC("t2s")
    to_simplified = cc.convert
    print("OpenCC 已启用：输出简体版文本")
except ImportError:
    to_simplified = lambda s: s
    print("未装 opencc：text 字段暂为繁体，之后可再转简体")


def api_get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_titles():
    """从目录页解析 120 回回目名。"""
    data = api_get({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": "三國演義", "format": "json", "formatversion": 2,
    })
    text = data["query"]["pages"][0]["extract"]
    titles = {}
    import re

    for line in text.splitlines():
        m = re.match(r"\s*第([一二三四五六七八九十百零]+)回\s+(.+)", line)
        if m:
            titles[len(titles) + 1] = m.group(2).strip()
    return titles


def html_to_text(html_text):
    """把 parse 接口返回的 HTML 转成纯文本，段落之间保留空行。"""
    import html as html_lib
    import re

    text = re.sub(r"(?is)<(script|style).*?</\1>", "", html_text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|tr|blockquote)>", "\n\n", text)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n\n".join(line for line in lines if line)


def fetch_one_chapter(num):
    """抓单回全文。用 parse 接口渲染整页再剥 HTML：有些回目正文是
    模板/跨页 transclusion 拼出来的，extracts 接口对这类页面会返回
    空文本（实测第 2 回为 0 字），parse 接口能拿到渲染后的全文。"""
    data = api_get({
        "action": "parse", "prop": "text", "disableeditsection": 1,
        "page": f"三國演義/第{num:03d}回",
        "format": "json", "formatversion": 2,
    })
    return html_to_text(data["parse"]["text"])


def fetch_chapters():
    """逐回抓取，每回落盘缓存到 corpus/raw/，中断后重跑只补没抓的。"""
    os.makedirs("corpus/raw", exist_ok=True)
    chapters = {}
    for num in range(1, 121):
        cache = f"corpus/raw/chapter_{num:03d}.txt"
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                text = f.read().strip()
            if len(text) >= 500:
                chapters[num] = text
                continue
        text = ""
        for attempt in range(5):
            try:
                text = fetch_one_chapter(num)
                if len(text) >= 500:
                    break
                print(f"第 {num} 回第 {attempt + 1} 次返回文本异常短（{len(text)} 字），重试")
                time.sleep(5)
            except Exception as e:
                # 429 = 被限流：必须退避等待，越重试越糟。等 30/60/120/240 秒。
                wait = 30 * (2 ** attempt)
                print(f"第 {num} 回第 {attempt + 1} 次请求失败：{e}，等 {wait} 秒再试")
                time.sleep(wait)
        if len(text) < 500:
            raise RuntimeError(
                f"第 {num} 回抓取失败或文本异常短（{len(text)} 字）。"
                "已抓的回目都缓存在 corpus/raw/，修好网络后重跑本脚本即可续上。"
            )
        with open(cache, "w", encoding="utf-8") as f:
            f.write(text)
        chapters[num] = text
        if num % 10 == 0 or num == 120:
            print(f"已抓 {len(chapters)}/120 回")
        time.sleep(2)  # 对维基文库服务器客气一点：0.5 秒间隔实测会触发 429 限流
    return chapters


def main():
    os.makedirs("corpus", exist_ok=True)
    titles = fetch_titles()
    print(f"回目名解析到 {len(titles)} 条")
    if len(titles) != 120:
        raise RuntimeError(
            f"回目名只解析到 {len(titles)} 条（应为 120），目录页格式可能变了，"
            "先停下来检查，不要带着缺目录的语料往下走。"
        )
    chapters = fetch_chapters()

    total_chars = 0
    with open("corpus/chapters.jsonl", "w", encoding="utf-8") as f:
        for i in range(1, 121):
            text = chapters.get(i, "")
            total_chars += len(text)
            f.write(json.dumps({
                "chapter": i,
                "title": to_simplified(titles.get(i, "")),
                "text_original": text,
                "text": to_simplified(text),
            }, ensure_ascii=False) + "\n")

    print(f"完成：120 回，共 {total_chars} 字，写入 corpus/chapters.jsonl")
    missing = [i for i in range(1, 121) if len(chapters.get(i, "")) < 500]
    if missing:
        print(f"警告：以下回目文本异常短，请检查：{missing}")
    else:
        print("验收通过：每回文本长度正常")


if __name__ == "__main__":
    main()
