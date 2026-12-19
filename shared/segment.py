"""発話文を合成区間に分割する (仕様 §4「応答時間を短くする」)。

- 60 文字以下の短文はそのまま 1 区間。
- 長文は句点・疑問符・感嘆符・改行を優先して区切る。
- それでも 60 文字を超える部分は読点や空白、最後は文字境界で区切る。
- 句読点は直前の区間に残し、空の区間は作らない。
"""

from __future__ import annotations

MAX_SEGMENT_CHARS = 60

SENTENCE_END = set("。．？！?!…")
CLOSERS = set("」』）)】〕〉》\"'”’")
SOFT_BREAK = set("、，,；;：: 　\t")


def ends_sentence(segment: str) -> bool:
    """区間が文末で終わるか (長い文を途中で区切った区間なら False)。"""
    body = segment.rstrip("".join(CLOSERS) + " \t")
    return body.endswith(tuple(SENTENCE_END) + (".",))


def _split_sentences(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "\r\n":
            out.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        is_end = ch in SENTENCE_END or (
            # 半角ピリオドは小数 (3.5) や略語を避け、空白か文末が続く場合だけ区切る
            ch == "." and (i + 1 == n or text[i + 1] in " \t\r\n")
        )
        if is_end:
            i += 1
            # 「!?」の連続や閉じ括弧は同じ区間に含める
            while i < n and (text[i] in SENTENCE_END or text[i] in CLOSERS or text[i] == "."):
                buf.append(text[i])
                i += 1
            out.append("".join(buf))
            buf = []
            continue
        i += 1
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip()]


def _split_long(sentence: str, limit: int) -> list[str]:
    if len(sentence) <= limit:
        return [sentence]
    # 読点・空白の直後で切れる単位に分け、limit を超えない範囲で貪欲に結合する
    pieces: list[str] = []
    buf = ""
    for ch in sentence:
        buf += ch
        if ch in SOFT_BREAK:
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)

    out: list[str] = []
    cur = ""
    for p in pieces:
        if len(cur) + len(p) <= limit:
            cur += p
            continue
        if cur.strip():
            out.append(cur)
        cur = ""
        while len(p) > limit:  # 区切りがない長い部分は文字境界で切る
            out.append(p[:limit])
            p = p[limit:]
        cur = p
    if cur.strip():
        out.append(cur)
    return [s.strip() for s in out if s.strip()]


def split_text(text: str, limit: int = MAX_SEGMENT_CHARS) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= limit and "\n" not in stripped and "\r" not in stripped:
        return [stripped]
    segments: list[str] = []
    for sentence in _split_sentences(stripped):
        segments.extend(_split_long(sentence, limit))
    return segments
