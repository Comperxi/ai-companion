"""Shared decisions for committed turns. No network calls or expression evaluation."""
import operator
import re
import unicodedata
from decimal import Decimal, localcontext

from .delegation import MARKER, ROUTING, route

MATH = re.compile(r"(?:計算[: ]*)?([+-]?\d{1,12}(?:\.\d{1,8})?)\s*([+*/×÷−-])\s*"
                  r"([+-]?\d{1,12}(?:\.\d{1,8})?)\s*(?:=|は|を計算して)?[?。]?")
TIME = re.compile(r"(?<!\d)(\d{1,2})(?:時|:)(\d{1,2})分?(?!\d)")
WALK = re.compile(r"(?:徒歩|歩いて|移動に)\s*(\d{1,3})分")
MARGIN = re.compile(r"(\d{1,3})分前")
OPS = {"+": operator.add, "-": operator.sub, "−": operator.sub, "*": operator.mul,
       "×": operator.mul, "/": operator.truediv, "÷": operator.truediv}
LONG = re.compile(r"(?:[1-9]\d{3,}字|移行計画|テストケース|要件定義|模範解答|全機能のコード|"
                  r"時間単位の行程|日ごとの行程|計算過程|詳細な設計|step.by.step.{0,30}implementation)", re.I)
REQUEST = re.compile(r"書いて|作って|作成|まとめて|出して|比較して|立てて|説明して|設計して|実装して|お願い|write|build|implement", re.I)
STYLE = """
Keep replies varied. Avoid repeating the last opening, habitual ellipses and unnecessary follow-up questions.
Never pretend to remember details absent from the provided history or memories."""


def calculate(text: str) -> str | None:
    text = unicodedata.normalize("NFKC", text.strip())
    match = MATH.fullmatch(text)
    if match:
        left, symbol, right = match.groups()
        if symbol in "/÷" and not Decimal(right):
            return "0では割れないよ。"
        with localcontext() as context:
            context.prec = 42
            value = OPS[symbol](Decimal(left), Decimal(right))
            return format(value.normalize(), "f")
    times, walks, margins = TIME.findall(text), WALK.findall(text), MARGIN.findall(text)
    if (len(times) == len(walks) == len(margins) == 1 and re.search(r"何時.*(?:出|出発)", text)
            and len(re.findall(r"\d+", text)) == 4 and not re.search("午前|午後|半|遅れ|変更", text)):
        hour, minute = map(int, times[0])
        total = hour * 60 + minute - int(walks[0]) - int(margins[0])
        if hour < 24 and minute < 60 and total >= 0:
            return f"{total // 60}時{total % 60:02d}分"
    return None


def requires_back(text: str) -> bool:
    text = unicodedata.normalize("NFKC", text)
    return bool(LONG.search(text) and REQUEST.search(text))


def front_stream(front, messages, limit, text, back):
    if text.strip() == "/task":
        yield "/task の後に依頼を書いてね。"
        return
    if text.startswith("/task ") or (back.manager.active and requires_back(text)):
        yield MARKER
        return
    answer = calculate(text)
    if answer is not None:
        yield answer
        return
    prompt = [dict(message) for message in messages]
    allow_delegate = back.manager.active and back.future is None
    prompt[0]["content"] += STYLE + (ROUTING if allow_delegate else "")
    for delta in route(front.stream(prompt, limit)):
        yield MARKER if delta is None else delta


def handoff(back, messages, lang):
    if not back.manager.active:
        return "委任先が未接続だよ。バックの設定を確認してね。"
    if back.future is not None:
        return "前の依頼を処理中だよ。終わってからもう一度頼んでね。"
    back.submit(messages)
    return {"ja": "少し時間がかかるから、まとめておくね。待ってる間も話せるよ。",
            "en": "I'll work on that. We can keep chatting in the meantime.",
            "zh": "我来整理一下，等的时候也可以继续聊。"}.get(lang, "処理中です。")
