"""Conservative transcript review. Never invent a replacement outside the dictionary."""
import re
import unicodedata

NEG = re.compile(r"ないで|ない|ません|ぬよう|するな|禁止|やめて|なくて|ずに")
NUMBER = re.compile(r"(?:[0-9]+|[〇零一二三四五六七八九十百千]+)(?:時|分|円|日|月|年|個|人|回|秒|歳|万|番)|[0-9]+")
NAME = re.compile(r"([一-龥ァ-ヴA-Za-z]{1,15})(?:さん|くん|様|ちゃん)")
DATE = re.compile("明後日|明日|昨日|今日|来週|今週|来月|[月火水木金土日]曜|午前|午後")
ACTION = re.compile("削除|消して|消さ|送信|送って|忘れて|予約|購入|上書き|支払|再生|止めて|覚えて")
UNCLEAR = re.compile(r"�|<unk>|(?:えっと|えーと|何だっけ|いや、?)")
ASK = {"number": "数字や日時の部分だけ、もう一度教えてくれる？",
       "name": "名前のところだけ、もう一度教えてくれる？",
       "neg": "するか、しないかの部分をもう一度教えてくれる？",
       "action": "どの操作を希望しているか、もう一度教えてくれる？"}


def kana(text):
    return "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c
                   for c in unicodedata.normalize("NFKC", text))


def near(a, b):
    """One insertion, deletion or substitution, for longer kana strings only."""
    if a == b:
        return True
    if min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    a, b = sorted((a, b), key=len)
    return any(b[:i] + b[i+1:] == a for i in range(len(b)))


def candidates(text, entries):
    found = set()
    for item in entries:
        if item["word"] in text or not any(c.casefold() in text.casefold() for c in item["context"] if c):
            continue
        for alias in item["aliases"]:
            if alias and alias in text:
                found.add(text.replace(alias, item["word"], 1))
        for token in re.findall(r"[ァ-ヶー]+|[ぁ-ゖー]+", text):
            if near(kana(token), kana(item["reading"])):
                found.add(text.replace(token, item["word"], 1))
    return found


def protected(text):
    t = unicodedata.normalize("NFKC", text)
    return {"neg": NEG.findall(t), "number": NUMBER.findall(t) + DATE.findall(t),
            "name": NAME.findall(t), "action": ACTION.findall(t)}


def needs_review(text, options):
    fields = protected(text)
    # Relative dates alone are frequent in casual speech.
    return bool(options or fields["neg"] or fields["name"] or fields["action"]
                or NUMBER.search(unicodedata.normalize("NFKC", text)) or UNCLEAR.search(text)
                or (DATE.search(text) and re.search("予定|会議|約束|教えて|リマイン", text)))


def decide(text, other, options):
    first = protected(text)
    if not other:
        return text, next((ASK[k] for k, v in first.items() if v), "")
    second = protected(other)
    for key in first:
        if first[key] != second[key]:
            return text, ASK[key]
    # Reject unconfirmed changes and ambiguous dictionary matches.
    if len(options) == 1:
        choice = next(iter(options))
        clean = lambda x: re.sub(r"[^\w]", "", x).casefold()
        if clean(choice) == clean(other) and protected(choice) == first:
            return choice, ""
    return text, ""
