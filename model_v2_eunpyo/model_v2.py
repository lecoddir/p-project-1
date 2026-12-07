"""턴 연결 모델 수정 실험. 패키지 루트(score.py, e5np.py가 있는 곳, C2 패키지)에서 실행.
  python model_v2.py run                 # 6개 조합: 합성 CV로 임계값 선택 → 학습 → dev 1회 채점
  python model_v2.py run --seed 1        # 변형 난수만 바꿔 흔들림 확인 (results_v2_seed1/)
  python model_v2.py test --config R2-D1 # 고른 조합으로 test/ 를 한 번만 채점
dev: dev/input.json 이 있으면 dev/, 없으면 verification/ (C 세트). 대화 내용은 출력하지 않는다.
ROOT 방식  R0=기존, R1=ROOT 행에 내용 특징, R2=ROOT를 별도 분류기로 판정
데이터     D0=기존 합성, D1=답변 길이 다양화 + 단서어 제거 (원본 세션당 변형 2개)
           D2=다시 쓴 합성 대화 (training/synthetic_D2/, 변형 없이 그대로 사용)  ← 사용자 요청으로 추가
"""
import argparse, hashlib, json, math, os, pickle, random, re, statistics, sys, time
import numpy as np
ROOT = os.getcwd(); sys.path.append(ROOT)
import consts as G
import e5np
from score import score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

OUT = os.path.join(ROOT, "results_v2")
CONFIGS = [f"{r}-{d}" for d in ("D0", "D1", "D2") for r in ("R0", "R1", "R2")]  # D2 추가
THRS = [round(x, 2) for x in np.arange(0.2, 0.81, 0.05)]
ROOT_THRS = [round(x, 2) for x in np.arange(0.2, 0.91, 0.05)]
CUE_FREE_TARGET, LEN_MIN, LEN_MAX = 0.80, 40, 3000

def J(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f: return json.load(f)
def pid(j): return "ROOT" if j < 0 else f"T{j+1:03d}"
def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1, random_state=0, deterministic=True, force_row_wise=True)

# ───── 합성 데이터 변형 (D1) ─────
CUES = f"(?:{G.REF})|(?:{G.BACK})|(?:{G.CMP})"
def has_cue(q): return bool(re.search(CUES, q))

def resize(answer, rng):
    if len(answer) <= 80: return answer  # 잡담 답변은 유지
    target = int(math.exp(rng.uniform(math.log(LEN_MIN), math.log(LEN_MAX))))
    if target <= len(answer): return answer[:target]
    sents = [s for s in re.split(r"(?<=[.!?다요])\s+", answer) if s] or [answer]
    out = answer
    while len(out) < target:
        rng.shuffle(sents)
        out += "\n\n- " + "\n- ".join(sents)
    return out[:target]

def augment(sessions, gold, copies=2, seed=0):
    qs = [t["user"] for s in sessions for t in s["turns"]]
    free = sum(not has_cue(q) for q in qs) / len(qs)
    p_drop = max(0.0, (CUE_FREE_TARGET - free) / (1 - free))
    out_s, out_g = [], {}
    for c in range(copies):
        rng = random.Random(seed + c)
        for s in sessions:
            sid = f"{s['session_id']}#{c}"
            turns = []
            for t in s["turns"]:
                q = t["user"]
                if has_cue(q) and rng.random() < p_drop:
                    stripped = q
                    while has_cue(stripped): stripped = re.sub(r"\s{2,}", " ", re.sub(CUES, "", stripped)).strip()
                    q = stripped or q
                turns.append(dict(t, user=q, assistant=resize(t["assistant"], rng)))
            out_s.append(dict(s, session_id=sid, turns=turns))
            out_g[sid] = gold[s["session_id"]]
    return out_s, out_g

# ───── 임베딩 (텍스트 해시 캐시) ─────
class Emb:
    def __init__(self):
        self.model = e5np.E5(os.path.join(ROOT, "e5_model"))
        self.path = os.path.join(OUT, "emb_cache.pkl")
        self.cache = {}
        if os.path.exists(self.path):
            with open(self.path, "rb") as f: self.cache = pickle.load(f)  # 이 스크립트가 만든 캐시만
    def one(self, text):
        k = hashlib.sha1(text.encode()).hexdigest()
        if k not in self.cache: self.cache[k] = self.model.encode([text])[0]
        return self.cache[k]
    def save(self):
        with open(self.path, "wb") as f: pickle.dump(self.cache, f)

# ───── 특징 (i번째 턴은 0..i만 사용) ─────
def prep(turn, emb, st):
    st["user"].append(turn["user"]); st["alen"].append(len(turn["assistant"]))
    st["Eu"].append(emb(turn["user"])); st["Ea"].append(emb(turn["assistant"]))
    st["tu"].append(G.toks(turn["user"])); st["ta"].append(G.toks(turn["assistant"]))

def new_state(): return {k: [] for k in ("user", "alen", "Eu", "Ea", "tu", "ta", "U", "A")}

def features(i, st, root_mode):
    q = st["user"][i]
    flags = [int(bool(re.search(p, q))) for p in (G.REF, G.BACK, G.CMP)] + [int(st["alen"][i] <= 80)]
    Ui, Eu = st["U"][i], st["Eu"][i]
    sa = [(Ui @ st["A"][j].T).toarray()[0, 0] for j in range(i)]
    su = [(Ui @ st["U"][j].T).toarray()[0, 0] for j in range(i)]
    ov = [len(st["tu"][i] & st["ta"][j]) / max(1, len(st["tu"][i])) for j in range(i)]
    ea = [float(Eu @ st["Ea"][j]) for j in range(i)]
    eu = [float(Eu @ st["Eu"][j]) for j in range(i)]
    rk = {j: r for r, j in enumerate(sorted(range(i), key=lambda j: -sa[j]))}
    erk = {j: r for r, j in enumerate(sorted(range(i), key=lambda j: -ea[j]))}
    cands, rows = [], []
    if root_mode == "R0":
        cands.append(-1); rows.append([1, 0, i, 0, 0, 0, 0, 0, 0, *flags, 0, 0, 0, 0, 0])
    if root_mode == "R1":
        cands.append(-1); rows.append([1, i, max(sa), max(su), max(sa), max(ov), 0, 0, 0, *flags, 0, 0, max(ea), max(eu), 0])
    for j in range(i):
        cands.append(j)
        rows.append([0, i - j, sa[j], su[j], sa[j], ov[j], st["alen"][j], int(j == 0), int(j == i - 1), *flags,
                     rk[j] / i, int(j == i - 1) * flags[0], ea[j], eu[j], erk[j] / i])
    turn_row = [i, *flags, len(q), max(sa), float(np.mean(sa)), sa[-1], max(su), su[-1], max(ov), ov[-1],
                max(ea), float(np.mean(ea)), ea[-1], max(eu), eu[-1]]
    return cands, np.array(rows, float), np.array(turn_row, float)

def fit_vec(sessions):
    texts = [t[k] for s in sessions for t in s["turns"] for k in ("user", "assistant")]
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2).fit(texts)

def build(sessions, gold, vec, emb, root_mode):
    items = []  # 턴 하나당 (sid, i, cands, X, turn_row, 정답집합)
    for s in sessions:
        st = new_state()
        for i, t in enumerate(s["turns"]):
            prep(t, emb.one, st); st["U"].append(vec.transform([t["user"]])); st["A"].append(vec.transform([t["assistant"]]))
            if i == 0 or not gold[s["session_id"]]["turns"][i].get("score", True): continue
            c, X, r = features(i, st, root_mode)
            g = {-1 if p == "ROOT" else int(p[1:]) - 1 for p in gold[s["session_id"]]["turns"][i]["parents"]}
            items.append((s["session_id"], i, c, X, r, g))
    return items

def train(items, root_mode):
    X = np.vstack([it[3] for it in items]); y = np.array([int(j in it[5]) for it in items for j in it[2]])
    pair = lgbm().fit(X, y)
    root = None
    if root_mode == "R2":
        root = lgbm().fit(np.array([it[4] for it in items]), np.array([int(-1 in it[5]) for it in items]))
    return pair, root

def probs(items, pair, root):
    out = []
    P = pair.predict_proba(np.vstack([it[3] for it in items]))[:, 1]
    R = root.predict_proba(np.array([it[4] for it in items]))[:, 1] if root is not None else [None] * len(items)
    k = 0
    for it, pr in zip(items, R):
        n = len(it[2]); out.append((it[2], P[k:k+n], pr, it[5])); k += n
    return out

def decide(cands, p, p_root, thr, rthr):
    if p_root is not None and p_root >= rthr: return {-1}
    return {j for j, pp in zip(cands, p) if pp >= thr} or {cands[int(np.argmax(p))]}

def f1_of(rows, thr, rthr):
    tp = fp = fn = 0
    for c, p, pr, g in rows:
        s = decide(c, p, pr, thr, rthr); tp += len(s & g); fp += len(s - g); fn += len(g - s)
    return 200 * tp / max(1, 2 * tp + fp + fn)

def cross_validate(sessions, gold, emb, root_mode):
    groups = [s["session_id"].split("#")[0] for s in sessions]
    oof = []
    for tr, te in GroupKFold(5).split(sessions, groups=groups):
        trs, tes = [sessions[k] for k in tr], [sessions[k] for k in te]
        vec = fit_vec(trs)  # fold 학습 세션으로만 (누수 제거)
        oof += probs(build(tes, gold, vec, emb, root_mode), *train(build(trs, gold, vec, emb, root_mode), root_mode))
    grid = [(f1_of(oof, t, rt), t, rt) for t in THRS for rt in (ROOT_THRS if root_mode == "R2" else [None])]
    return max(grid, key=lambda x: x[0])

# ───── 추론 (한 턴씩) ─────
def predict(sessions, M, emb_fn):
    preds, ms = [], []
    for s in sessions:
        st, turns = new_state(), []
        for i, t in enumerate(s["turns"]):
            t0 = time.perf_counter()
            prep(t, emb_fn, st)
            st["U"].append(M["vec"].transform([t["user"]])); st["A"].append(M["vec"].transform([t["assistant"]]))
            sel = {-1}
            if i:
                c, X, r = features(i, st, M["root_mode"])
                p = M["pair"].predict_proba(X)[:, 1]
                pr = M["root"].predict_proba(r[None])[:, 1][0] if M["root"] is not None else None
                sel = decide(c, p, pr, M["thr"], M["rthr"])
            ms.append((time.perf_counter() - t0) * 1000)
            turns.append({"turn_id": t["turn_id"], "parents": [pid(j) for j in sorted(sel)]})
        preds.append({"session_id": s["session_id"], "turns": turns})
    return preds, statistics.median(ms)

def evaluate(gold_list, inp, preds):
    prev = [{"session_id": s["session_id"], "turns": [{"turn_id": t["turn_id"], "parents": [pid(i - 1)]}
             for i, t in enumerate(s["turns"])]} for s in inp]
    m, b = score(gold_list, preds), score(gold_list, prev)
    per = [(score([g], preds), score([g], prev)) for g in gold_list]
    def f1(xs):
        tp, fp, fn = (sum(x[k] for x in xs) for k in ("TP", "FP", "FN"))
        return 200 * tp / max(1, 2 * tp + fp + fn)
    rng, d = random.Random(0), []
    for _ in range(10000):
        pick = rng.choices(per, k=len(per))
        d.append(f1([x[0] for x in pick]) - f1([x[1] for x in pick]))
    d.sort()
    P = {(s["session_id"], t["turn_id"]): set(t["parents"]) for s in preds for t in s["turns"]}
    root_pred = root_hit = root_gold = 0
    for s in gold_list:
        for t in s["turns"]:
            if not t.get("score", True): continue
            p = "ROOT" in P[(s["session_id"], t["turn_id"])]; g = "ROOT" in t["parents"]
            root_pred += p; root_gold += g; root_hit += p and g
    return dict(F1=round(m["F1"], 2), TP=m["TP"], FP=m["FP"], FN=m["FN"], root_pred=root_pred, root_hit=root_hit,
                root_gold=root_gold, prev_F1=round(b["F1"], 2), diff=round(m["F1"] - b["F1"], 2),
                diff_ci95=[round(d[250], 2), round(d[9749], 2)])

def run(seed=0):
    global OUT
    if seed: OUT = os.path.join(ROOT, f"results_v2_seed{seed}")
    os.makedirs(OUT, exist_ok=True)
    emb = Emb()
    syn = J("training", "synthetic_data", "input.json")
    sg = {g["session_id"]: g for g in J("training", "synthetic_data", "gold.json")}
    folder = "dev" if os.path.exists(os.path.join(ROOT, "dev", "input.json")) else "verification"
    dev_in, dev_gold = J(folder, "input.json"), J(folder, "gold.json")
    data = {"D0": (syn, sg), "D1": augment(syn, sg, seed=seed * 100),
            "D2": (J("training", "synthetic_D2", "input.json"),  # D2 추가
                   {g["session_id"]: g for g in J("training", "synthetic_D2", "gold.json")})}
    for name, (ss, _) in data.items():
        turns = [t for s in ss for t in s["turns"]]
        lens = np.array([len(t["assistant"]) for t in turns])
        print(f"{name}: 세션 {len(ss)} 턴 {len(turns)} 단서 없는 질문 {np.mean([not has_cue(t['user']) for t in turns]):.1%} "
              f"답변 길이 p10/50/90 {np.percentile(lens, [10, 50, 90]).astype(int).tolist()}", flush=True)
    results = {"dev_folder": folder, "seed": seed}
    for cfg in CONFIGS:
        root_mode, d = cfg.split("-")
        ss, gold = data[d]
        cv, thr, rthr = cross_validate(ss, gold, emb, root_mode)
        vec = fit_vec(ss)
        pair, root = train(build(ss, gold, vec, emb, root_mode), root_mode)
        M = dict(pair=pair, root=root, vec=vec, thr=thr, rthr=rthr, root_mode=root_mode)
        with open(os.path.join(OUT, f"model_{cfg}.pkl"), "wb") as f: pickle.dump(M, f)
        preds, _ = predict(dev_in, M, emb.one)
        with open(os.path.join(OUT, f"pred_{cfg}.json"), "w", encoding="utf-8") as f: json.dump(preds, f, ensure_ascii=False)
        results[cfg] = dict(synthetic_cv_F1=round(cv, 2), thr=thr, root_thr=rthr, **evaluate(dev_gold, dev_in, preds))
        print(cfg, json.dumps(results[cfg], ensure_ascii=False), flush=True)
        emb.save()
    with open(os.path.join(OUT, "dev_results.json"), "w", encoding="utf-8") as f: json.dump(results, f, ensure_ascii=False, indent=1)

def test(cfg):
    done = os.path.join(OUT, "test_result.json")
    if os.path.exists(done): sys.exit("test는 이미 한 번 실행했습니다. 다시 실행하지 않습니다.")
    if cfg not in CONFIGS: sys.exit(f"--config {CONFIGS}")
    with open(os.path.join(OUT, f"model_{cfg}.pkl"), "rb") as f: M = pickle.load(f)  # run이 만든 파일만
    inp, gold = J("test", "input.json"), J("test", "gold.json")
    model = e5np.E5(os.path.join(ROOT, "e5_model"))
    preds, med = predict(inp, M, lambda s: model.encode([s])[0])  # 캐시 없이 시간 측정
    res = dict(config=cfg, median_ms=round(med, 1), api_tokens=0, **evaluate(gold, inp, preds))
    with open(os.path.join(OUT, "pred_test.json"), "w", encoding="utf-8") as f: json.dump(preds, f, ensure_ascii=False)
    with open(done, "w", encoding="utf-8") as f: json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "test"]); ap.add_argument("--config"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run(a.seed) if a.cmd == "run" else test(a.config)
