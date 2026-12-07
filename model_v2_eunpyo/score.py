"""지침서 방식 micro F1 채점. 사용: python score.py gold.json predictions.json
predictions.json: [{"session_id":..,"turns":[{"turn_id":"T002","parents":["T001"]}, ...]}]
parents가 빈 리스트/없음 = 보류(정답 부모 수만큼 FN). 첫 문답·score=false는 제외."""
import json, sys
def score(gold, pred):
    P = {s["session_id"]: {t["turn_id"]: t.get("parents") for t in s["turns"]} for s in pred}
    TP = FP = FN = 0; dup = 0
    for s in gold:
        pt = P.get(s["session_id"], {})
        for t in s["turns"]:
            if not t.get("score", True): continue
            g = set(t["parents"]); tid = t["turn_id"]; num = int(tid[1:])
            raw = pt.get(tid) or []
            if len(raw) != len(set(raw)): dup += 1
            p = set(raw); valid = set()
            for x in p:
                if x == "ROOT": valid.add(x); continue
                try: ok = x.startswith("T") and 1 <= int(x[1:]) < num   # 없는/미래/자기 연결 → FP
                except ValueError: ok = False
                if ok: valid.add(x)
                else: FP += 1
            TP += len(g & valid); FP += len(valid - g); FN += len(g - valid)
    f1 = None if TP + FP + FN == 0 else 100 * 2 * TP / (2 * TP + FP + FN)
    return dict(TP=TP, FP=FP, FN=FN, F1=f1, 중복오류=dup)
if __name__ == "__main__":
    print(score(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))))
