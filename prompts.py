"""Prompt construction and answer parsing.

Instructions stay in English for every language, so only the passage language
changes between conditions (Dey et al. already studied instruction language).
"""
import re

from data import LETTERS

SYSTEM = ("You are taking a reading-comprehension test. Read the passage and answer "
          "the multiple-choice question. Reply with only the letter of the correct "
          "option: A, B, C or D.")

REASONING_SYSTEM = {
    "en": ("You are taking a reading-comprehension test. Read the passage and the "
           "multiple-choice question. Think step by step in English, then finish with "
           "a final line of the form 'Answer: X' where X is A, B, C or D."),
    "ur": ("You are taking a reading-comprehension test. Read the passage and the "
           "multiple-choice question. Think step by step in Urdu, then finish with "
           "a final line of the form 'Answer: X' where X is A, B, C or D."),
}


def format_item(item):
    opts = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, item["options"]))
    return f"Passage: {item['passage']}\n\nQuestion: {item['question']}\n{opts}"


def build_messages(item, shots=(), reasoning=None):
    """Chat messages for one test item.

    shots: solved example items (few-shot), shown as earlier user/assistant turns.
    reasoning: None, 'en' or 'ur' (step-by-step reasoning language).
    """
    system = REASONING_SYSTEM[reasoning] if reasoning else SYSTEM
    msgs = [{"role": "system", "content": system}]
    for ex in shots:
        msgs.append({"role": "user", "content": format_item(ex)})
        msgs.append({"role": "assistant", "content": ex["gold"]})
    msgs.append({"role": "user", "content": format_item(item)})
    return msgs


# "answer" is case-insensitive, but the letter must be uppercase ("answer: a man" is not A).
_ANSWER_LINE = re.compile(r"(?i:answer)(?:\s+is)?\s*[:\-]?\s*\**\(?([ABCD])\b")
_LEADING = re.compile(r"^\W*\(?([ABCD])(?:\)|\.|:|\s|$)")
_STANDALONE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")


def parse_answer(text):
    """Extract A-D from a model reply. Returns None if it cannot be parsed."""
    if not text:
        return None
    text = text.strip()
    matches = _ANSWER_LINE.findall(text)
    if matches:
        return matches[-1].upper()
    m = _LEADING.match(text)
    if m:
        return m.group(1)
    letters = set(_STANDALONE.findall(text))
    if len(letters) == 1:
        return letters.pop()
    return None
