"""LongMemEval 的判分：提示词是官方原文，判分模型换成和答题模型不同家的，所以成绩不能和官方榜单比。

提示词来自 https://github.com/xiaowu0162/LongMemEval 的 src/evaluation/evaluate_qa.py，MIT License，Copyright (c) 2024 Di Wu。
"""
from __future__ import annotations

import re
from typing import Any

from openai import AsyncOpenAI

from benchmarks.browsecomp_plus.judge import JUDGE_MODEL
from benchmarks.browsecomp_plus.run import GATEWAY, GATEWAY_KEY

_BASE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
)
_COMPLETE = (
    "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, "
    "you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. "
)
_DAYS = (
    "In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
    "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
)
_UPDATED = (
    "If the response contains some previous information along with an updated answer, the response should be considered as correct "
    "as long as the updated answer is the required answer."
)
_CASE = "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
_PLAIN = _BASE + _COMPLETE + _CASE
PROMPTS = {
    "single-session-user": _PLAIN,
    "single-session-assistant": _PLAIN,
    "multi-session": _PLAIN,
    "temporal-reasoning": _BASE + _COMPLETE + _DAYS + _CASE,
    "knowledge-update": _BASE + _UPDATED + _CASE,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
        "The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal information correctly."
        "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
    ),
}
ABSTENTION = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. "
    "The model could say that the information is incomplete, or some other information is given but the asked information is not."
    "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? Answer yes or no only."
)


def unanswerable(id: str) -> bool:
    return id.endswith("_abs")


def grading_prompt(item: dict[str, Any], response: str) -> str:
    template = ABSTENTION if unanswerable(item["question_id"]) else PROMPTS[item["question_type"]]
    return template.format(item["question"], item["answer"], response)


def parse_verdict(text: str) -> bool:
    """官方只看有没有 yes；这个判分模型可能先写理由，所以取最后一个 yes 或 no。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if not (verdicts := re.findall(r"\b(yes|no)\b", text.lower())):
        raise ValueError("判分结果里没有 yes 或 no")
    return verdicts[-1] == "yes"


async def judge(item: dict[str, Any], response: str) -> dict[str, Any]:
    client = AsyncOpenAI(api_key=GATEWAY_KEY, base_url=GATEWAY, timeout=300)
    reply = await client.chat.completions.create(
        model=JUDGE_MODEL, messages=[{"role": "user", "content": grading_prompt(item, response)}]
    )
    text = reply.choices[0].message.content or ""
    return {"id": item["question_id"], "judge": JUDGE_MODEL, "correct": parse_verdict(text), "raw": text}
