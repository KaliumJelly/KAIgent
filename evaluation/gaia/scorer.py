"""GAIA 官方的判分规则和作答要求。

question_scorer、normalize_number_str、split_string、normalize_str 和 PROMPT 来自 GAIA 官方排行榜，许可证是 Apache-2.0，
全文在同一目录的 LICENSE-APACHE：
  https://huggingface.co/spaces/gaia-benchmark/leaderboard/tree/9f133d71362e77b3539f1514f31b9c101a545fec
  判分在 scorer.py，作答要求在 content.py。
改动：去掉了 print 和 warnings，免得在屏幕上显示答案；补了类型，写法更短。判分结果和原来一样。
final_answer 是我们写的：官方只收最后的答案，没有给出怎么从回答里取。
"""
from __future__ import annotations

import re
import string

PROMPT = (
    "You are a general AI assistant. I will ask you a question. Report your thoughts, and finish your answer with the following template: "
    "FINAL ANSWER: [YOUR FINAL ANSWER]. YOUR FINAL ANSWER should be a number OR as few words as possible OR a comma separated list of numbers "
    "and/or strings. If you are asked for a number, don't use comma to write your number neither use units such as $ or percent sign unless "
    "specified otherwise. If you are asked for a string, don't use articles, neither abbreviations (e.g. for cities), and write the digits in "
    "plain text unless specified otherwise. If you are asked for a comma separated list, apply the above rules depending of whether the element "
    "to be put in the list is a number or a string."
)


def normalize_number_str(number_str: str) -> float:
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        return float("inf")


def split_string(s: str) -> list[str]:
    return re.split("[,;]", s)


def normalize_str(input_str: str, remove_punct: bool = True) -> str:
    """去掉空白，转成小写；remove_punct 时再去掉标点。"""
    text = re.sub(r"\s", "", input_str).lower()
    return text.translate(str.maketrans("", "", string.punctuation)) if remove_punct else text


def is_float(element: str) -> bool:
    try:
        float(element)
        return True
    except ValueError:
        return False


def question_scorer(model_answer: str | None, ground_truth: str) -> bool:
    if model_answer is None:
        model_answer = "None"
    if is_float(ground_truth):
        return normalize_number_str(model_answer) == float(ground_truth)
    if any(char in ground_truth for char in [",", ";"]):
        wanted, given = split_string(ground_truth), split_string(model_answer)
        if len(wanted) != len(given):
            return False
        return all(
            normalize_number_str(one) == float(want) if is_float(want) else normalize_str(one, remove_punct=False) == normalize_str(want, remove_punct=False)
            for one, want in zip(given, wanted)
        )
    return normalize_str(model_answer) == normalize_str(ground_truth)


def final_answer(text: str) -> str | None:
    """最后一个 FINAL ANSWER: 后面的第一行，去掉 Markdown 的星号和反引号。没有时返回 None。"""
    parts = re.split(r"FINAL ANSWER[*`\s]*[:：]", text, flags=re.I)
    lines = [line.strip("*` \t\r") for line in parts[-1].split("\n")] if len(parts) > 1 else []
    return next(filter(None, lines), None)
