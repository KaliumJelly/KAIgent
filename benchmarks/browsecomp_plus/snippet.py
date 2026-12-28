"""从正文里选出和搜索词最匹配的一段，给 search 当摘要。只用标准库，检索服务的独立环境也能导入。"""
import math
import re

PASSAGE_CHARS = 1500  # 普通英文约 350 个 token，加上开头的说明仍在 512 以内
STEP_CHARS = 500  # 相邻两段错开这么多，其余部分重叠
KEEP_CHARS = 20_000  # 从选中的位置往后留这么多，官方代码再截到 512 个 token
TITLE_CHARS = 150
STOPWORDS = frozenset(
    "a an and are as at be but by for from had has have he her his in into is it its not of on or"
    " she that the their they this to was were which who whom whose will with".split()
)


def best_excerpt(text: str, query: str) -> str:
    """返回从最匹配的位置开始的正文，前面注明标题，以及这不是文档开头。没有匹配，或开头就是最匹配的，原样返回。"""
    start = best_start(text, query)
    if start == 0:
        return text
    # 不写具体位置：写了的话，模型打开文档时会直接从那里读，跳过前面的内容。
    title = re.match(r"---\ntitle: *(.+)", text)
    name = f' of "{title[1].strip()[:TITLE_CHARS]}"' if title else ""
    return f"[Excerpt{name}, not the beginning of the document]\n{text[start : start + KEEP_CHARS]}"


def best_start(text: str, query: str) -> int:
    """把正文切成有重叠的片段，按 BM25 的方式打分：词频加逆文档频率，这里的“文档”是片段。同分取靠前的。"""
    if len(text) <= PASSAGE_CHARS:
        return 0
    lowered = text.lower()
    if len(lowered) != len(text):  # 个别字符转小写后变长，位置会对不上
        lowered = text
    last = math.ceil((len(text) - PASSAGE_CHARS) / STEP_CHARS)
    scores: dict[int, float] = {}
    for word in set(re.findall(r"\w+", query.lower())) - STOPWORDS:
        counts: dict[int, int] = {}
        # 先用 find 找，比逐词切分整篇快得多，最长的文档有上千万字符。
        at = lowered.find(word)
        while at >= 0:
            end = at + len(word)
            if not (at and _is_word(lowered[at - 1])) and not (end < len(lowered) and _is_word(lowered[end])):
                first = max(0, math.ceil((end - PASSAGE_CHARS) / STEP_CHARS))
                for index in range(first, min(at // STEP_CHARS, last) + 1):
                    counts[index] = counts.get(index, 0) + 1
            at = lowered.find(word, end)
        rarity = math.log(1 + (last + 1 - len(counts) + 0.5) / (len(counts) + 0.5))
        for index, count in counts.items():
            scores[index] = scores.get(index, 0.0) + rarity * count * 2.2 / (count + 1.2)
    if not scores:
        return 0
    start = min(scores, key=lambda index: (-scores[index], index)) * STEP_CHARS
    # 不从单词中间开始。
    while 0 < start < len(text) and _is_word(text[start - 1]) and _is_word(text[start]):
        start -= 1
    return start


def _is_word(char: str) -> bool:
    return char.isalnum() or char == "_"
