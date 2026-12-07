"""judge.json(독립 판단) vs gold.json 비교. gold에서는 parents/score만 사용.
사용: python compare.py  (verify/ 안에서 경로 자동)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOTDIR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))   # llm_exp/
sys.path.insert(0, ROOTDIR)
from score import score  # 패키지 루트 score.py

gold = json.load(open(os.path.join(HERE, "..", "gold.json"), encoding="utf-8"))
judge = json.load(open(os.path.join(HERE, "judge.json"), encoding="utf-8"))
J = {(j["session_id"], j["turn_id"]): j for j in judge}
unsure = sorted(k for k, j in J.items() if j["parents"] == ["UNSURE"])

def kind(g, p, tid):
    g, p = set(g), set(p); n = int(tid[1:]); prev = f"T{n-1:03d}"
    if ("ROOT" in g) != ("ROOT" in p): return "ROOT 여부 차이"
    if len(g) > 1 and p < g: return "여러 부모 누락"
    if len(p) > 1 and g < p: return "여러 부모 과잉"
    if (prev in g) != (prev in p): return "먼 부모 vs 바로 앞 턴"
    return "기타(다른 이전 턴)"

g_f, p_f, rows, per = [], [], [], {}
eq = tot = 0
judged_sids = {j["session_id"] for j in judge}
skipped = sorted(s["session_id"] for s in gold if s["session_id"] not in judged_sids)
gold = [s for s in gold if s["session_id"] in judged_sids]
for s in gold:
    sid = s["session_id"]; gt, pt = [], []
    per.setdefault(sid, {"n": 0, "mis": []})
    for t in s["turns"]:
        tid = t["turn_id"]
        if tid == "T001" or not t.get("score", True): continue
        j = J.get((sid, tid))
        if j is None: print("판단 누락:", sid, tid); continue
        if j["parents"] == ["UNSURE"]: continue
        gt.append({"turn_id": tid, "parents": t["parents"], "score": True})
        pt.append({"turn_id": tid, "parents": j["parents"]})
        tot += 1; per[sid]["n"] += 1
        if set(t["parents"]) == set(j["parents"]): eq += 1
        else:
            per[sid]["mis"].append(tid)
            rows.append(dict(session_id=sid, turn_id=tid, gold=t["parents"], judge=j["parents"],
                             type=kind(t["parents"], j["parents"], tid), reason=j["reason"]))
    g_f.append({"session_id": sid, "turns": gt}); p_f.append({"session_id": sid, "turns": pt})

print(f"턴 일치율: {eq}/{tot} = {100*eq/tot:.1f}%  (UNSURE {len(unsure)}개 제외)")
print("연결선 micro:", score(g_f, p_f))
print("\n세션별:")
for g, p in zip(g_f, p_f):
    sid = g["session_id"]; sc = score([g], [p])
    print(f"  {sid}: 판단 {per[sid]['n']}턴, 불일치 {len(per[sid]['mis'])} {per[sid]['mis']}  F1={sc['F1']:.1f}")
if skipped: print("\n판단 안 한 세션(비교 제외):", skipped)
if len(sys.argv) > 2:   # 예: python compare.py D2S011 D2S016 → 구간 소계
    lo, hi = sys.argv[1], sys.argv[2]
    gs = [g for g in g_f if lo <= g["session_id"] <= hi]; ps = [p for p in p_f if lo <= p["session_id"] <= hi]
    n = sum(len(g["turns"]) for g in gs); m = sum(len(per[g["session_id"]]["mis"]) for g in gs)
    print(f"\n소계 {lo}~{hi}: 턴 일치 {n-m}/{n} = {100*(n-m)/n:.1f}%, 연결선", score(gs, ps))
print("\nUNSURE:", [f"{s}/{t}" for s, t in unsure])
print("\n불일치 목록:")
for r in rows: print(f"  {r['session_id']} {r['turn_id']}: gold={r['gold']} judge={r['judge']} [{r['type']}] ({r['reason']})")
from collections import Counter
print("\n유형별:", dict(Counter(r["type"] for r in rows)))
json.dump(rows, open(os.path.join(HERE, "mismatches.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
