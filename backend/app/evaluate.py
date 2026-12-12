"""노드 연결 방법 비교·평가와 판단 헤드 학습.

    python -m app.evaluate eval/sample_conversations.json           방법별 비교표
    python -m app.evaluate eval/sample_conversations.json --llm     Claude Haiku 5.5 판단도 함께 비교 (API 비용 발생)
    python -m app.evaluate eval/my_labels.json --fit                판단 헤드 학습 → app/judge_weights.json

입력 형식은 /api/sessions/{id}/export 결과와 같다.
  turns[k].parent      정답 부모 문답의 순번(1부터). 0 = 중심(새 주제)
  turns[k].parent_alt  (선택) 정답으로 함께 인정할 부모 순번들
  turns[k].relation    정답 관계 유형 (new_topic, elaborate, example, compare, correct)

비교하는 방법
  직전 문답  항상 바로 앞 문답에 연결 (가장 단순한 기준선)
  유사도만   임베딩 유사도가 가장 높은 이전 문답에 연결 (새 주제는 판단하지 않음)
  판단 모델  유사도 + 직전 여부·지시어·키워드 신호를 판단 헤드가 확률로 종합 (앱에서 쓰는 방법)
  LLM 판단   Claude Haiku 5.5에게 후보 목록을 주고 고르게 함 (--llm, 비교용)
결과는 보고서에 붙여 넣을 수 있게 마크다운 표로 출력한다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config, textutil
from .judge import GAP_SCALE, RELATIONS, Features, Judge, Weights, answer_text, question_text, score, softmax

LABELS = {"baseline": "직전 문답", "similarity": "유사도만", "judge": "판단 모델", "llm": "LLM 판단"}


@dataclass
class Example:
    conv: int
    seq: int
    question: str
    answer_head: str
    candidates: list[tuple[int, str, str]]  # LLM 판단에 줄 (순번, 질문, 답변 앞부분)
    feats: Features
    gold: set[int]          # 정답 위치들: 0 = 중심, k = k번째 문답
    gold_parent: int
    gold_relation: str | None


def load_conversations(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["conversations"] if isinstance(data, dict) else data


def build_examples(judge: Judge, convs: list[dict]) -> tuple[list[Example], list[list[dict]]]:
    examples, all_nodes = [], []
    for ci, conv in enumerate(convs):
        nodes = []
        for k, t in enumerate(conv["turns"], start=1):
            quote = t.get("quote") or {}
            nodes.append({"id": k, "seq": k, "question": t["q"], "answer": t["a"], "title": t.get("title") or "",
                          "quote_text": quote.get("text"), "quote_node_id": quote.get("from")})
        texts = []
        for n in nodes:
            q = question_text(n)
            texts += [q, answer_text(n) or q]
        vecs = judge.embedder.embed(texts)
        for k, n in enumerate(nodes):
            n["_q"], n["_a"] = vecs[2 * k], vecs[2 * k + 1]
        all_nodes.append(nodes)
        for k, (n, t) in enumerate(zip(nodes, conv["turns"]), start=1):
            if k == 1 or t.get("parent") is None or n["quote_text"]:
                continue  # 첫 문답은 항상 중심, 인용 문답은 출처가 정해져 있으므로 평가에서 뺀다
            feats = judge.features(n, nodes[: k - 1], n["_q"], n["_a"])
            gold = {int(t["parent"])} | {int(x) for x in t.get("parent_alt", [])}
            candidates = [(c["seq"], c["question"], answer_text(c)[:300]) for c in nodes[: k - 1]]
            examples.append(Example(ci, k, t["q"], answer_text(n)[:300], candidates, feats, gold,
                                    int(t["parent"]), t.get("relation")))
    return examples, all_nodes


def predict(examples: list[Example], w: Weights, llm_verdicts: list | None = None) -> dict[str, list]:
    """방법별 (부모 예측, 관계 예측) 목록. 부모 0 = 새 주제."""
    preds: dict[str, list] = {"baseline": [], "similarity": [], "judge": []}
    for ex in examples:
        rule = textutil.rule_relation(ex.feats.cue)
        preds["baseline"].append((ex.seq - 1, rule))
        # 새 주제 문턱값을 두면 샘플에서 오히려 정확도가 떨어져서, 가장 강한 형태(항상 최근접)로 비교한다
        preds["similarity"].append((int(np.argmax(ex.feats.sim)) + 1, rule))
        p, pr = score(ex.feats, w)
        preds["judge"].append((int(np.argmax(p)), RELATIONS[int(np.argmax(pr))]))
    if llm_verdicts is not None:
        preds["llm"] = [(v.parent, v.relation) for v in llm_verdicts]
    return preds


def pct(a: int, b: int) -> str:
    return f"{a / b:.1%} ({a}/{b})" if b else "-"


def metrics(examples: list[Example], preds: list) -> dict[str, str]:
    parent_ok = sum(p in ex.gold for ex, (p, _) in zip(examples, preds))
    non_adjacent = [(ex, p) for ex, (p, _) in zip(examples, preds) if ex.gold_parent != ex.seq - 1]
    # 재현율: 정답이 새 주제인 문답 중 새 주제로 맞힌 비율 / 정밀도: 새 주제로 예측한 것 중 맞은 비율
    new_gold = sum(ex.gold_parent == 0 for ex in examples)
    new_found = sum(p == 0 and ex.gold_parent == 0 for ex, (p, _) in zip(examples, preds))
    new_pred = sum(p == 0 for p, _ in preds)
    new_right = sum(p == 0 and 0 in ex.gold for ex, (p, _) in zip(examples, preds))
    relation = [(ex, r) for ex, (_, r) in zip(examples, preds)
                if ex.gold_parent != 0 and ex.gold_relation in RELATIONS]
    return {
        "부모 연결 정확도": pct(parent_ok, len(examples)),
        "└ 정답이 직전 문답이 아닐 때": pct(sum(p in ex.gold for ex, p in non_adjacent), len(non_adjacent)),
        "새 주제 재현율": pct(new_found, new_gold),
        "새 주제 정밀도": pct(new_right, new_pred),
        "관계 유형 정확도": pct(sum(r == ex.gold_relation for ex, r in relation), len(relation)),
    }


def report(examples: list[Example], w: Weights, accept: float, llm_verdicts: list | None = None,
           verbose: bool = False) -> dict:
    preds = predict(examples, w, llm_verdicts)
    table = {m: metrics(examples, ps) for m, ps in preds.items()}
    methods = list(preds)
    print("| 항목 | " + " | ".join(LABELS[m] for m in methods) + " |")
    print("|---|" + "---|" * len(methods))
    for row in table["judge"]:
        print(f"| {row} | " + " | ".join(table[m][row] for m in methods) + " |")

    # 판단 모델만의 지표: 확신할 때만 자동 확정하고 나머지는 '확인 필요'로 넘긴다
    acc_n = acc_ok = rev_n = rev_ok = 0
    for ex in examples:
        p, _ = score(ex.feats, w)
        ok = int(np.argmax(p)) in ex.gold
        if p.max() >= accept:
            acc_n, acc_ok = acc_n + 1, acc_ok + ok
        else:
            rev_n, rev_ok = rev_n + 1, rev_ok + ok
    print(f"\n판단 모델 자동 확정(확률 ≥ {accept:.2f}): {pct(acc_n, len(examples))}, "
          f"그중 정확도 {pct(acc_ok, acc_n)} / '확인 필요'로 넘긴 {rev_n}건 중 맞았던 것 {rev_ok}건")

    if verbose:
        print()
        for i, ex in enumerate(examples):
            guesses = "  ".join(f"{LABELS[m]}={preds[m][i][0]}" for m in methods)
            mark = "O" if preds["judge"][i][0] in ex.gold else "X"
            print(f"  {mark} [{ex.conv + 1}-{ex.seq:>2}] 정답 {sorted(ex.gold)}  {guesses}  {ex.question[:30]}")
    return table


def run_llm(examples: list[Example]) -> list:
    from .llm_judge import PRICE_INPUT, PRICE_OUTPUT, LlmJudge

    judge = LlmJudge()
    verdicts = []
    print(f"LLM 판단 실행 중 ({judge.model}, {len(examples)}회 호출)", end="", flush=True)
    for ex in examples:
        verdicts.append(judge.judge(ex.question, ex.answer_head, ex.candidates))
        print(".", end="", flush=True)
    tokens_in = sum(v.input_tokens for v in verdicts)
    tokens_out = sum(v.output_tokens for v in verdicts)
    cost = (tokens_in * PRICE_INPUT + tokens_out * PRICE_OUTPUT) / 1_000_000
    seconds = [v.seconds * 1000 for v in verdicts]
    print(f"\nLLM 판단 1회 응답 시간 중앙값 {statistics.median(seconds):.0f} ms, "
          f"입력 {tokens_in:,} / 출력 {tokens_out:,} 토큰, 비용 약 ${cost:.4f}\n")
    return verdicts


def fit(examples: list[Example], init: Weights, l2: float = 0.02, lr: float = 0.05, steps: int = 3000) -> Weights:
    """판단 헤드 가중치를 학습한다 (조건부 로짓 + 관계 softmax, L2 정규화, Adam)."""
    sim_center = float(np.median([ex.feats.center[1] for ex in examples]))
    params = [init.parent.copy(), init.center.copy(), init.relation.copy()]
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    b1, b2 = 0.9, 0.999
    for step in range(1, steps + 1):
        wp, wc, wr = params
        grads = [np.zeros_like(x) for x in params]
        for ex in examples:
            fc = ex.feats.center.copy()
            fc[1] = GAP_SCALE * (fc[1] - sim_center)
            p = softmax(np.concatenate([[fc @ wc], ex.feats.parent @ wp]))
            gold = sorted(ex.gold)
            y = np.zeros_like(p)
            y[gold] = p[gold] / p[gold].sum()
            dz = p - y
            grads[1] += dz[0] * fc
            grads[0] += ex.feats.parent.T @ dz[1:]
            if ex.gold_parent != 0 and ex.gold_relation in RELATIONS:
                pr = softmax((ex.feats.relation * wr).sum(axis=1))
                pr[RELATIONS.index(ex.gold_relation)] -= 1
                grads[2] += pr[:, None] * ex.feats.relation
        for i in range(3):
            g = grads[i] / len(examples) + l2 * params[i]
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            params[i] = params[i] - lr * (m[i] / (1 - b1 ** step)) / (np.sqrt(v[i] / (1 - b2 ** step)) + 1e-8)
    return Weights(sim_center, *params)


def cross_validate(examples: list[Example], init: Weights, n_convs: int) -> tuple[int, int]:
    """대화 하나씩 빼고 학습한 뒤 뺀 대화로 채점한다 (학습 데이터를 외워 버리는 효과 확인용)."""
    ok = total = 0
    for c in range(n_convs):
        train = [e for e in examples if e.conv != c]
        test = [e for e in examples if e.conv == c]
        if not train or not test:
            continue
        w = fit(train, init)
        for e in test:
            ok += int(np.argmax(score(e.feats, w)[0])) in e.gold
            total += 1
    return ok, total


def benchmark(judge: Judge, all_nodes: list[list[dict]]) -> None:
    """실제 서버 경로(judge.decide)로 새 문답 하나를 판단하는 데 걸리는 시간을 잰다."""
    times = []
    for nodes in all_nodes:
        for k in range(2, len(nodes) + 1):
            node = {key: v for key, v in nodes[k - 1].items() if not key.startswith("_")}
            started = time.perf_counter()
            judge.decide(node, nodes[: k - 1])
            times.append((time.perf_counter() - started) * 1000)
    if times:
        print(f"판단 모델 문답 1개 판단 시간: 중앙값 {statistics.median(times):.0f} ms, 최대 {max(times):.0f} ms "
              f"(임베딩·근거 구절 포함, {len(times)}회)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="노드 연결 방법 비교·평가와 판단 헤드 학습")
    parser.add_argument("path", type=Path, help="정답 라벨이 달린 대화 JSON")
    parser.add_argument("--llm", action="store_true", help="Claude Haiku 5.5 판단도 함께 비교 (API 비용 발생)")
    parser.add_argument("--fit", action="store_true", help="판단 헤드 가중치를 학습해 저장")
    parser.add_argument("--out", type=Path, default=config.JUDGE_WEIGHTS, help="학습한 가중치 저장 위치")
    parser.add_argument("--accept", type=float, default=config.JUDGE_ACCEPT, help="자동 확정 기준 확률")
    parser.add_argument("--verbose", "-v", action="store_true", help="문답별 판정 출력")
    args = parser.parse_args()

    judge = Judge()
    print(f"판단 모델: {judge.embedder.name} (불러오기 {judge.embedder.load_ms:.0f} ms)")
    convs = load_conversations(args.path)
    examples, all_nodes = build_examples(judge, convs)
    print(f"대화 {len(convs)}개, 평가 문답 {len(examples)}개\n")

    llm_verdicts = None
    if args.llm:
        if config.HAS_ANTHROPIC_CREDENTIALS:
            llm_verdicts = run_llm(examples)
        else:
            print("ANTHROPIC_API_KEY가 없어 LLM 판단 비교는 건너뜁니다 (backend/.env 확인).\n")

    report(examples, judge.weights, args.accept, llm_verdicts, args.verbose)
    benchmark(judge, all_nodes)

    if args.fit:
        if len(convs) >= 2:
            ok, total = cross_validate(examples, judge.weights, len(convs))
            print(f"\n[학습 검증] 대화 하나씩 빼고 학습했을 때 부모 연결 정확도 {pct(ok, total)}")
        weights = fit(examples, judge.weights)
        weights.meta = {"model": judge.embedder.name, "trained_on": args.path.name, "examples": len(examples)}
        print("\n[학습한 가중치 — 학습 데이터 기준이라 실제보다 높게 나온다]")
        report(examples, weights, args.accept, None, args.verbose)
        args.out.write_text(json.dumps(weights.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
