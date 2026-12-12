"""텍스트 정리: 마크다운 → 평문, 근거 문장 후보, 신호어, 키워드, 대체 제목."""
import math
import re

RELATION_LABELS = {
    "new_topic": "새 주제",
    "elaborate": "추가 설명",
    "example": "예시 요청",
    "compare": "비교",
    "correct": "정정",
}

_CODE_FENCE = re.compile(r"```.*?```", re.S)
_MATH_BLOCK = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]", re.S)
_MATH_INLINE = re.compile(r"\$[^$\n]+\$|\\\(.*?\\\)")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML = re.compile(r"<[^>]+>")
_EMPHASIS = re.compile(r"(\*\*|__|~~|\*)(?=\S)(.+?)(?<=\S)\1")
_LINE_PREFIX = re.compile(r"^\s{0,3}(?:#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)", re.M)
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}.*$", re.M)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WS = re.compile(r"\s+")


def strip_inline(text: str) -> str:
    """한 줄 안의 마크다운 기호(링크, 강조, HTML)를 걷어내 화면에 보이는 글자만 남긴다."""
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML.sub("", text)
    for _ in range(2):  # **굵게 *기울임*** 같은 중첩 처리
        text = _EMPHASIS.sub(r"\2", text)
    return text


def plain_text(md: str) -> str:
    """임베딩용 평문. 코드와 수식은 지우고 마크다운 기호를 걷어낸다."""
    t = _CODE_FENCE.sub(" ", md)
    t = _MATH_BLOCK.sub(" ", t)
    t = _MATH_INLINE.sub(" ", t)
    t = _INLINE_CODE.sub(r"\1", t)
    t = _TABLE_SEP.sub(" ", t)
    t = _LINE_PREFIX.sub("", t)
    t = strip_inline(t).replace("|", " ")
    return _WS.sub(" ", t).strip()


def first_sentence(md: str, limit: int = 80) -> str:
    """답변의 첫 문장. 답변 모델이 요약을 주지 않았을 때 노드 요약 대신 쓴다."""
    text = plain_text(md)
    sentence = _SENTENCE_END.split(text, maxsplit=1)[0].strip() if text else ""
    return sentence[:limit] + ("…" if len(sentence) > limit else "")


def evidence_sentences(md: str, limit: int = 60) -> list[str]:
    """근거 구절 후보 문장.

    화면에 렌더링된 글자와 그대로 대조할 수 있도록, 수식·코드·표가 섞인 문장은 뺀다.
    """
    t = _CODE_FENCE.sub("\n", md)
    t = _MATH_BLOCK.sub("\n", t)
    out: list[str] = []
    for line in t.splitlines():
        line = line.strip()
        if not line or line.startswith("|"):
            continue
        line = _LINE_PREFIX.sub("", line)
        for sent in _SENTENCE_END.split(line):
            if "$" in sent or "`" in sent or "\\(" in sent:
                continue
            sent = _WS.sub(" ", strip_inline(sent)).strip()
            if 8 <= len(sent) <= 240:
                out.append(sent)
                if len(out) >= limit:
                    return out
    return out


# ── 신호어 ──
# 바로 앞 답변을 가리키는 지시어
DEIXIS_CUES = (
    "그거", "그것", "그건", "그게", "그걸", "이거", "이것", "이건", "이게", "이걸", "저거",
    "방금", "그럼", "그러면", "그렇다면", "그 부분", "이 부분", "해당", "거기", "여기서", "그중", "그 중",
    "다시 설명",
)
# 직전이 아니라 예전 문답으로 돌아가는 말
RETURN_CUES = (
    "아까", "앞에서", "앞의", "위에서", "위의", "위 내용", "처음에", "전에 말한", "전에 설명", "예전에",
)
NEWTOPIC_CUES = (
    "갑자기", "다른 얘기", "다른 질문", "딴 얘기", "주제를 바꿔", "주제 바꿔", "새로운 질문",
    "별개로", "그건 그렇고", "상관없는",
)
COMPARE_CUES = (
    "비교", "차이", "다른 점", "다른점", "공통점", "대비", "뭐가 달라", "어떻게 달라", "뭐가 다르",
    "어떻게 다르", "장단점", "둘 다", "둘의", "두 가지", "두 개", "둘 중", "어느 쪽", "어떤 게 더",
    "뭐가 더", "더 나은", "더 좋",
)
EXAMPLE_CUES = (
    "예시로", "예시 들", "예시 좀", "예시를", "예시 보여", "예를 들어", "예제", "사례", "보여줘",
    "보여 줘", "계산해", "직접 해", "코드로",
)
CORRECT_CUES = (
    "틀린", "틀렸", "틀리지", "잘못", "오류", "아닌 것 같", "아닌거 같", "아닌 거 같", "아니지 않",
    "아니잖", "이상한데", "이상해", "맞아?", "맞나", "맞는지", "정정", "모순", "헷갈", "반대 아니",
    "확실해", "말이 안",
)
_VS = re.compile(r"(?<![a-z])vs\.?(?![a-z])")
# "예시 하나만 들어줘"처럼 사이에 말이 끼어도 잡되, "계산 예시에서 왜…"처럼 예시를 가리키기만 하는 말은 빼려고
# '예시' 바로 뒤 몇 글자 안에 요청하는 말이 올 때만 예시 요청으로 본다
_EXAMPLE_REQUEST = re.compile(r"예시.{0,8}?(들어|보여|알려|줘|주세요|부탁)")


def cues(question: str) -> dict[str, bool]:
    q = question.lower()
    return {
        "deixis": any(c in q for c in DEIXIS_CUES),
        "return": any(c in q for c in RETURN_CUES),
        "newtopic": any(c in q for c in NEWTOPIC_CUES),
        "compare": any(c in q for c in COMPARE_CUES) or bool(_VS.search(q)),
        "example": any(c in q for c in EXAMPLE_CUES) or bool(_EXAMPLE_REQUEST.search(q)),
        "correct": any(c in q for c in CORRECT_CUES),
    }


def rule_relation(cue: dict[str, bool]) -> str:
    """신호어만으로 정하는 관계 유형 (기준선·대비책)."""
    for rel in ("correct", "compare", "example"):
        if cue.get(rel):
            return rel
    return "elaborate"


# ── 키워드 ──
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]+|[가-힣]{2,}")
_PARTICLES = (
    "에서는", "으로는", "에게서", "이라는", "라는", "으로", "에서", "에게", "까지", "부터", "처럼",
    "보다", "이랑", "하고", "이란", "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도",
    "만", "랑", "로", "란",
)
_STOPWORDS = {
    "그거", "그것", "그건", "그게", "그걸", "이거", "이것", "이건", "이게", "저거", "그럼", "그러면",
    "그리고", "근데", "그런데", "혹시", "정확히", "어떻게", "무엇", "뭐야", "뭔가", "뭐가", "설명",
    "설명해줘", "설명해", "알려줘", "알려", "해줘", "보여줘", "있어", "없어", "하는", "되는", "거야",
    "건가", "인가", "궁금", "궁금한데", "다시", "아까", "방금", "이번엔", "이번", "그냥", "보통", "말이야",
    "들어줘", "예시", "예제", "자세히", "말해줘", "부분", "계산해줘", "비교해줘", "정리해줘", "보여", "알려",
    "the", "and", "for", "what", "how",
}


def keywords(text: str) -> set[str]:
    out = set()
    for w in _WORD.findall(text):
        w = w.lower()
        if w in _PARTICLES:
            continue
        if "가" <= w[0] <= "힣":
            for p in _PARTICLES:
                if w.endswith(p) and len(w) - len(p) >= 2:
                    w = w[: -len(p)]
                    break
        if len(w) >= 2 and w not in _STOPWORDS:
            out.add(w)
    return out


def overlap(new: set[str], other: set[str]) -> float:
    return len(new & other) / len(new) if new else 0.0


def idf_table(docs: list[set[str]]) -> dict[str, float]:
    """대화 안에서 드문 단어일수록 큰 가중치. '알고리즘'처럼 어디에나 나오는 단어는 거의 0이 된다."""
    df: dict[str, int] = {}
    for d in docs:
        for w in d:
            df[w] = df.get(w, 0) + 1
    n = len(docs)
    return {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()} | {"": math.log((n + 1) / 0.5)}


def weighted_overlap(new: set[str], other: set[str], idf: dict[str, float]) -> float:
    if not new:
        return 0.0
    unseen = idf[""]
    total = sum(idf.get(w, unseen) for w in new)
    return sum(idf.get(w, unseen) for w in new & other) / total


# ── 대체 제목 (답변 모델이 제목을 주지 않았을 때) ──
_FILLERS = re.compile(
    r"^(?:(?:그럼|그러면|그렇다면|근데|그런데|그리고|혹시|아|음|오|이번엔|갑자기 궁금한데|그거|그게|그건|이거|이건)[\s,.!~]*)+"
)


def fallback_title(question: str, parent_title: str | None = None, relation: str | None = None,
                   quote: str | None = None) -> str:
    q = _WS.sub(" ", question).strip()
    q = _FILLERS.sub("", q).rstrip("?？!.~ ")
    # "예시 들어줘"처럼 내용어가 없는 질문만 부모 제목을 빌려 쓴다
    if parent_title and relation and relation != "new_topic" and not keywords(q):
        return f"{parent_title} · {RELATION_LABELS.get(relation, '후속')}"[:40]
    if not q and quote:
        q = _WS.sub(" ", quote).strip()
    return q[:28] + ("…" if len(q) > 28 else "") or "질문"
