"""LLM-as-judge with a strict rubric. The judge model is configurable and always reported."""

from __future__ import annotations

import json
import re

from legal_rag.generate import LLM

JUDGE_SYSTEM = """You are a strict grader of answers produced by a legal question-answering \
system. You are given SOURCES (the only material the system could use), a QUESTION, the \
system's ANSWER and a REFERENCE (the key fact or facts a correct answer must contain).

Grade two things independently:
- grounded: 1 only if EVERY factual or legal statement in the ANSWER is directly supported by \
the SOURCES text. Give 0 if any statement (a number, a deadline, an actor, a condition) is not \
stated in the sources, comes from outside knowledge, or applies a rule from a different context \
than the question asks about. Citation markers such as [1] do not make a statement true.
- correct: 1 only if the ANSWER contains the key fact(s) of the REFERENCE and does not \
contradict them. Extra true detail is fine. Give 0 if a key fact is missing, wrong or hedged away.

Reply with JSON only: {"grounded": 0 or 1, "correct": 0 or 1, "reason": "<one short sentence>"}"""


def _parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {
            "grounded": int(d["grounded"]),
            "correct": int(d["correct"]),
            "reason": str(d.get("reason", ""))[:300],
        }
    except (ValueError, KeyError, TypeError):
        return None


def grade(judge: LLM, question: str, sources: list[str], answer: str, reference: str) -> dict:
    src = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(sources, 1))
    user = f"SOURCES:\n{src}\n\nQUESTION: {question}\n\nANSWER: {answer}\n\nREFERENCE: {reference}"
    for _ in range(2):
        out = _parse(judge.generate(JUDGE_SYSTEM, user))
        if out:
            return out
    return {"grounded": None, "correct": None, "reason": "judge output could not be parsed"}
