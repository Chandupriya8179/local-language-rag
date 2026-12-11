"""Run the evaluation set and write a report.

    python -m ragbot eval --retriever tfidf
    python -m ragbot eval --retriever hybrid --generator hf     (needs optional packages)
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

from .config import EVAL_SET, RESULTS_DIR
from .metrics import faithfulness, recall_at_k, reciprocal_rank
from .pipeline import RagPipeline


def load_eval(path: str = EVAL_SET) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(retriever: str = "tfidf", generator: str = "extractive", ks=(1, 3), out_dir: str = RESULTS_DIR):
    pipe = RagPipeline(retriever=retriever, generator=generator, k=max(ks))
    rows = []
    for item in load_eval():
        ans = pipe.ask(item["question"], lang=item["lang"])
        ids = []
        for chunk in ans.retrieved:  # keep first occurrence of each scheme, in rank order
            if chunk.scheme_id not in ids:
                ids.append(chunk.scheme_id)
        context = " ".join(c.text for c in ans.sources)
        faith = faithfulness(ans.text, context)
        rows.append({
            **item,
            "answer": ans.text,
            "retrieved": ids,
            **{f"recall@{k}": recall_at_k(ids, item["gold_scheme"], k) for k in ks},
            "mrr": reciprocal_rank(ids, item["gold_scheme"]),
            "faithfulness": faith["score"],
            "answer_has_key_fact": float(item["must_contain"] in ans.text),
        })

    metrics = [f"recall@{k}" for k in ks] + ["mrr", "faithfulness", "answer_has_key_fact"]

    def avg(subset, m):
        return sum(r[m] for r in subset) / len(subset) if subset else 0.0

    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["lang"]].append(r)
    summary = {"all": {m: avg(rows, m) for m in metrics}}
    for lg, subset in sorted(by_lang.items()):
        summary[lg] = {m: avg(subset, m) for m in metrics}

    os.makedirs(out_dir, exist_ok=True)
    tag = f"{retriever}_{generator}"
    with open(os.path.join(out_dir, f"eval_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)

    lines = [f"# Evaluation report ({tag})", "", f"Questions: {len(rows)}", "",
             "| Group | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for group, vals in summary.items():
        lines.append(f"| {group} | " + " | ".join(f"{vals[m]:.2f}" for m in metrics) + " |")
    failures = [r for r in rows if r["recall@1"] < 1]
    lines += ["", f"Questions where the right scheme was NOT ranked first: {len(failures)}"]
    for r in failures:
        lines.append(f"- [{r['lang']}] {r['question']}  -> got {r['retrieved'][:3]}, wanted {r['gold_scheme']}")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, f"eval_{tag}.md"), "w", encoding="utf-8") as f:
        f.write(report)
    return summary, report
