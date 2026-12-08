#!/usr/bin/env python3
"""Summary eval: the 40 held-out articles (train/data/summ_eval.jsonl) summarized exactly as digest.py does,
then judged by the DeepSeek teacher against the article text.

  python3 eval/summ.py --label base --lora '[{"id":0,"scale":0},{"id":1,"scale":0}]' [--url http://127.0.0.1:8090]
  python3 eval/summ.py --label base --rejudge     # score the saved summaries again

Scores: summaries with no error (a claim the text doesn't support or contradicts), main point captured,
numbers all found in the text, average words. Results: eval/results/summ-<label>.jsonl.
"""
import argparse, json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "train"), os.path.join(HERE, "..")]
from gen import Teacher, numbers_ok, parse_json  # noqa: E402
from gen_summ import EVAL, user_msg  # noqa: E402
import digest as D  # noqa: E402

JUDGE = """You check a short summary against the article it summarizes. Be strict and literal.
An error is any claim in the summary that the article does not state or that contradicts it: wrong numbers,
invented names or facts, a baseline's property credited to the method (or the reverse), a commenter's words
credited to the author, a question presented as an argument.
Reply with JSON only: {"errors": ["<each error, one short line>"], "main_point": <true if the summary states
what the article is mainly about and its key takeaway, false if vague, generic or off-target>}"""


def summarize(url, lora, a):
    body = {"messages": [{"role": "system", "content": D.PROMPT}, {"role": "user", "content": user_msg(a)}],
            "max_tokens": 150, "temperature": 0, "lora": lora}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--rejudge", action="store_true", help="re-judge the saved summaries of --label, no server needed")
    ap.add_argument("--lora", default="[]", help='per-request adapter scales, e.g. [{"id":0,"scale":1}]')
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    a = ap.parse_args()
    arts, lora = [json.loads(l) for l in open(EVAL)], json.loads(a.lora)
    res = os.path.join(HERE, "results", f"summ-{a.label}.jsonl")
    if a.rejudge:
        saved = {r["url"]: r["summary"] for r in map(json.loads, open(res))}
        outs = [saved[x["url"]] for x in arts]
    else:
        outs = [summarize(a.url, lora, x) for x in arts]  # one at a time: the server's slots
    teach = Teacher(len(arts) + 5)

    def judge(pair):
        art, s = pair
        v = parse_json(teach(JUDGE, f"ARTICLE:\n{user_msg(art)}\n\nSUMMARY:\n{s}", temperature=0, json_mode=True,
                               max_tokens=4000))  # covers the judge's hidden reasoning; at 1500 a third came back empty
        v = {"errors": v, "main_point": False} if isinstance(v, list) else v  # judge sometimes sends just the list
        return v or {"errors": ["(judge reply unreadable)"], "main_point": False}

    with ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(judge, zip(arts, outs)))
    rows = [{"url": x["url"], "kind": x["kind"], "title": x["title"], "summary": s, "errors": v.get("errors", []),
             "main_point": bool(v.get("main_point")), "numbers_ok": numbers_ok(s, x["title"], x["text"])}
            for x, s, v in zip(arts, outs, verdicts)]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(res, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pct = lambda rs, k: f"{100 * sum(k(r) for r in rs) / max(len(rs), 1):.0f}%"
    print(f"{'':10} {'n':>3} {'no error':>9} {'main pt':>8} {'nums ok':>8} {'words':>6}")
    for kind in ["all", "paper", "hn-link", "hn-text", "feed"]:
        rs = [r for r in rows if kind == "all" or r["kind"] == kind]
        words = sum(len(r["summary"].split()) for r in rs) / max(len(rs), 1)
        print(f"{kind:10} {len(rs):3} {pct(rs, lambda r: not r['errors']):>9} {pct(rs, lambda r: r['main_point']):>8} "
              f"{pct(rs, lambda r: r['numbers_ok']):>8} {words:6.0f}")
    print("judge:", teach.status())
