"""수정 전 gold(_backup_20261206_before_fix/gold.json)와 현재 gold.json 비교.
parents/score가 바뀐 턴을 찾고, 그 턴을 뺀 '독립 검증' 점수를 계산. D2S009는 대화 자체가 재작성되어 별도."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); D2 = os.path.join(HERE, "..")
sys.path.insert(0, os.path.abspath(os.path.join(D2, "..", "..")))
from score import score
old = {s["session_id"]: {t["turn_id"]: t for t in s["turns"]} for s in json.load(open(os.path.join(D2, "_backup_20261206_before_fix", "gold.json"), encoding="utf-8"))}
cur = json.load(open(os.path.join(D2, "gold.json"), encoding="utf-8"))
judge = {(j["session_id"], j["turn_id"]): j["parents"] for j in json.load(open(os.path.join(HERE, "judge.json"), encoding="utf-8"))}
changed, rescored = [], []
for s in cur:
    sid = s["session_id"]
    if sid == "D2S009": continue
    for t in s["turns"]:
        o = old.get(sid, {}).get(t["turn_id"])
        if o is None: continue
        if set(o["parents"]) != set(t["parents"]):
            j = judge.get((sid, t["turn_id"]))
            changed.append((sid, t["turn_id"], o["parents"], t["parents"], j, set(t["parents"]) == set(j or [])))
        if o.get("score", True) != t.get("score", True): rescored.append((sid, t["turn_id"], t.get("score", True)))
print(f"parents 변경 {len(changed)}턴 (D2S009 제외):")
for c in changed: print(f"  {c[0]} {c[1]}: {c[2]} → {c[3]}  판단자={c[4]}  {'판단자와 일치' if c[5] else '판단자와 다름'}")
print(f"score 변경 {len(rescored)}턴:", [f"{a}/{b}={c}" for a, b, c in rescored])
skip = {(c[0], c[1]) for c in changed} | {(a, b) for a, b, _ in rescored}
def build(exclude_sids=()):
    g, p = [], []
    for s in cur:
        sid = s["session_id"]
        if sid in exclude_sids: continue
        gt, pt = [], []
        for t in s["turns"]:
            tid = t["turn_id"]; jp = judge.get((sid, tid))
            if tid == "T001" or not t.get("score", True) or jp in (None, ["UNSURE"]) or (sid, tid) in skip: continue
            gt.append({"turn_id": tid, "parents": t["parents"]}); pt.append({"turn_id": tid, "parents": jp})
        g.append({"session_id": sid, "turns": gt}); p.append({"session_id": sid, "turns": pt})
    return g, p
g, p = build(); n = sum(len(s["turns"]) for s in g)
eq = sum(set(a["parents"]) == set(b["parents"]) for gs, ps in zip(g, p) for a, b in zip(gs["turns"], ps["turns"]))
print(f"\n독립 검증(변경 턴 제외, 새 D2S009 포함): 턴 {eq}/{n} = {100*eq/n:.1f}%,", score(g, p))
g2, p2 = build({"D2S009"}); print("독립 검증(변경 턴·D2S009 제외):", score(g2, p2))
g9 = [s for s in g if s["session_id"] == "D2S009"]; p9 = [s for s in p if s["session_id"] == "D2S009"]
print("새 D2S009 단독:", len(g9[0]["turns"]), "턴", score(g9, p9))
