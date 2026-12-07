"""합성 대화 D2 빌드·검사 (AGENT_TASK_model_fix.md 6장 취지)
  python training/synthetic_D2/build.py          # sessions/*.txt → input.json / gold.json / report.json + 통계
세션 파일 형식:
  ### T003 | parents=T002 | type=prev | clue=단서 없음 | intent=추가 설명
  Q: 질문 한 줄
  A:
  답변 (여러 줄, 코드·마크다운 가능)
검사: 턴 번호 연속, 부모 유효(이전 턴·chat 제외), 답변 40~3,000자, 질문에 턴 번호 노출 금지,
      단서 라벨과 consts.py의 REF/BACK/CMP 정규식 일치(단서 없음·키워드·인용·주제 전환 말이면 정규식에 안 걸려야 함),
      인용은 부모 답변에 글자 그대로 있어야 함.
채점 제외(gold score=false): 첫 턴, intent가 NO_SCORE_INTENTS인 턴(세션 전체 마무리 인사 — chat 형식, 마지막 턴만).
"""
import collections, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import consts as G

CUES = f"(?:{G.REF})|(?:{G.BACK})|(?:{G.CMP})"
LEAK = r"T\d{2,3}|\d+\s*번째\s*(?:질문|답변|문답)|\d+번\s*(?:질문|답변|문답)"
TYPES = {"root", "prev", "back", "multi", "correct", "chat"}
CUE_CLUE = {"지시어": G.REF, "되돌아가는 말": G.BACK, "명시적 비교": G.CMP}
FREE_CLUE = {"단서 없음", "키워드", "인용", "주제 전환 말"}
LENGTHS = {"short": (5, 10), "medium": (11, 30), "long": (31, 60)}
NO_SCORE_INTENTS = {"마무리 인사"}   # 특정 턴이 아니라 세션 전체에 대한 인사 → 채점 제외
HDR = re.compile(r"^### (T\d{3}) \| (.+)$")
quotes = lambda s: re.findall(r"[\"“‘]([^\"”’]{4,})[\"”’]", s)
has_cue = lambda q: bool(re.search(CUES, q))


def parse(path):
    turns, cur, mode = [], None, None
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    for ln in lines:
        m = HDR.match(ln)
        if m:
            meta = dict(kv.split("=", 1) for kv in (x.strip() for x in m.group(2).split("|")))
            cur = {"turn_id": m.group(1), "meta": meta, "user": "", "a": []}; turns.append(cur); mode = None
        elif cur is not None and mode is None and ln.startswith("Q: "):
            cur["user"] = ln[3:].strip()
        elif cur is not None and ln.strip() == "A:" and mode is None:
            mode = "a"
        elif cur is not None and mode == "a":
            cur["a"].append(ln)
    for t in turns:
        t["assistant"] = "\n".join(t.pop("a")).strip()
    return turns


def check(sid, turns):
    errs = []
    ids = {}
    for i, t in enumerate(turns):
        tid, m, u, a = t["turn_id"], t["meta"], t["user"], t["assistant"]
        if tid != f"T{i+1:03d}": errs.append(f"{tid}: 번호 불연속")
        ty, clue = m.get("type"), m.get("clue")
        pars = [p.strip() for p in m.get("parents", "").split(",")]
        if ty not in TYPES: errs.append(f"{tid}: type {ty}")
        if not u: errs.append(f"{tid}: 질문 없음")
        if not 40 <= len(a) <= 3000: errs.append(f"{tid}: 답변 {len(a)}자")
        if re.search(LEAK, u): errs.append(f"{tid}: 턴 번호 노출")
        if i == 0 and (pars != ["ROOT"] or ty != "root"): errs.append(f"{tid}: 첫 턴은 ROOT/root")
        if ty == "root" and pars != ["ROOT"]: errs.append(f"{tid}: root인데 부모 {pars}")
        if ty != "root" and "ROOT" in pars: errs.append(f"{tid}: ROOT 부모인데 type {ty}")
        for p in pars:
            if p == "ROOT": continue
            if p not in ids or ids[p] >= i: errs.append(f"{tid}: 부모 {p} 없음/뒤쪽")
            elif turns[ids[p]]["meta"]["type"] == "chat" and ty != "chat": errs.append(f"{tid}: chat 턴 {p}을 부모로 씀")
        if ty == "chat" and pars != [turns[i-1]["turn_id"]]: errs.append(f"{tid}: chat 부모는 직전 턴")
        if m.get("intent") in NO_SCORE_INTENTS and (ty != "chat" or i != len(turns) - 1):
            errs.append(f"{tid}: '{m.get('intent')}'는 마지막 chat 턴에만")
        if ty == "multi" and len(pars) < 2: errs.append(f"{tid}: multi 부모 2개 미만")
        if ty in ("prev", "back", "correct", "root", "chat") and len(pars) != 1: errs.append(f"{tid}: 부모 1개여야 함")
        if ty == "back" and int(pars[0][1:]) > i - 1: errs.append(f"{tid}: back인데 직전 턴")
        if clue in CUE_CLUE:
            if not re.search(CUE_CLUE[clue], u): errs.append(f"{tid}: 단서 '{clue}' 정규식 불일치: {u}")
        elif clue in FREE_CLUE:
            if has_cue(u): errs.append(f"{tid}: '{clue}'인데 단서 정규식에 걸림 {re.findall(CUES, u)}: {u}")
        else: errs.append(f"{tid}: clue {clue}")
        if clue == "인용":
            pans = " ".join(turns[ids[p]]["assistant"] for p in pars if p in ids)
            qs = quotes(u)
            if not qs or any(q not in pans for q in qs): errs.append(f"{tid}: 인용이 부모 답변에 없음")
        ids[tid] = i
    return [f"{sid} {e}" for e in errs]


def bucket(n): return next(k for k, (lo, hi) in LENGTHS.items() if lo <= n <= hi)


def main():
    files = sorted(glob.glob(os.path.join(HERE, "sessions", "D2S*.txt")))
    inp, gold, report, errs = [], [], [], []
    for fp in files:
        sid = os.path.splitext(os.path.basename(fp))[0]
        turns = parse(fp)
        errs += check(sid, turns)
        inp.append({"session_id": sid, "turns": [{"turn_id": t["turn_id"], "user": t["user"], "assistant": t["assistant"]} for t in turns]})
        gold.append({"session_id": sid, "turns": [dict(turn_id=t["turn_id"], parents=[p.strip() for p in t["meta"]["parents"].split(",")],
                     score=i > 0 and t["meta"].get("intent") not in NO_SCORE_INTENTS, type=t["meta"]["type"], clue=t["meta"]["clue"], intent=t["meta"]["intent"]) for i, t in enumerate(turns)]})
        report.append({"session_id": sid, "length": bucket(len(turns)), "turns": len(turns),
                       "first_turn_refs": sum("T001" in g["parents"] for g in gold[-1]["turns"][2:])})  # T003 이후(직전 연결 제외)
    if errs:
        print("검사 실패:"); print("\n".join(errs)); sys.exit(1)
    for name, obj in (("input", inp), ("gold", gold), ("report", report)):
        with open(os.path.join(HERE, f"{name}.json"), "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=1)
    T = [t for s in inp for t in s["turns"]]; Gs = [t for s in gold for t in s["turns"] if t["score"]]
    lens = np.array([len(t["assistant"]) for t in T])
    md = sum(bool(re.search(r"```|^\s*[-*] |^\s*\d+\. |^\|.*\|$|^#+ |\*\*", t["assistant"], re.M)) for t in T)
    code = sum("```" in t["assistant"] for t in T)
    print(f"세션 {len(inp)} | 길이 {dict(collections.Counter(r['length'] for r in report))} | 문답 {len(T)} | 판단 {len(Gs)}")
    print(f"단서 정규식에 안 걸리는 질문 {np.mean([not has_cue(t['user']) for t in T]):.1%} (목표 약 80%)")
    print(f"ROOT 비율(첫 턴 제외) {np.mean(['ROOT' in t['parents'] for t in Gs]):.1%} (기존 합성 15.9%)")
    print(f"첫 턴 재참조 턴 {sum(r['first_turn_refs'] for r in report)}개, 있는 세션 {sum(r['first_turn_refs'] > 0 for r in report)}/{len(report)}")
    print(f"답변 길이 min/p10/50/90/max {lens.min()}/{'/'.join(map(str, np.percentile(lens, [10, 50, 90]).astype(int)))}/{lens.max()}"
          f" | 300~810자 밖 {np.mean((lens < 300) | (lens > 810)):.0%} | 1,500자 초과 {np.mean(lens > 1500):.0%}")
    print(f"코드 블록 답변 {code}개, 마크다운 답변 {md}개 / {len(T)}")
    tc = collections.Counter(t["type"] for t in Gs); print("유형:", {k: f"{v/len(Gs):.1%}" for k, v in tc.most_common()})
    print("단서:", dict(collections.Counter(t["clue"] for t in Gs).most_common()))


if __name__ == "__main__":
    main()
