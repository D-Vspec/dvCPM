#!/usr/bin/env python3
"""Run the held-out eval against a llama-server (Pi or laptop) and score tool choice, arguments and answers.

  python3 eval/run.py --url http://127.0.0.1:8090 --label base [--jobs 4] [--only stack_media_library]
Tool calls are answered with fakes.py outputs (seeded per case, so runs are comparable), never real data.
Writes eval/results/<label>.jsonl and prints a per-tool table. Self-check: python3 eval/run.py --test
"""
import argparse, inspect, json, os, random, re, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "train")]
import cases as C  # noqa: E402
import fakes  # noqa: E402

TOOLS = json.load(open(os.path.join(HERE, "tools.json")))
NARRATION = re.compile(r"\b(the|a) (tool|function)\b[^.]{0,40}\b(was|is|has been) (used|called|invoked)|"
                       r"\b(stack_\w+|web_lookup|trilium_save|file_glob_search|grep_search)\b", re.I)


def expected(case):
    t = case["tool"]
    return set() if t is None else {t} if isinstance(t, str) else set(t)


def tool_output(name, case, seed):
    gen = fakes.GENERATORS.get(name)
    if not gen:
        return f"error: unknown tool {name}"
    params = inspect.signature(gen).parameters
    kw = {k: v for k, v in (case.get("fx") or {}).items() if k in params}
    return gen(random.Random(seed), **kw)[1]


def pick_seed(case, i):
    """first seed whose fixtures let every regex check match, so checks aren't silently skipped"""
    pats = [p for p in case.get("expect", []) if not p.startswith("=")]
    for seed in range(i * 1000, i * 1000 + 200):
        text = "\n".join(tool_output(t, case, seed) for t in sorted(expected(case)))
        if all(re.search(p.removeprefix("any:"), text, re.M) for p in pats):
            return seed
    return i * 1000


def present(val, answer):
    val = val.strip()
    if not val:
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", val)
    if nums and re.fullmatch(r"[\d.]+(?: ?[A-Za-z%°]+)?", val):  # a measurement: compare the number
        return any(abs(float(n) - float(nums[0])) < 1e-9 for n in re.findall(r"\d+(?:\.\d+)?", answer))
    return val.lower() in answer.lower()


def check(pattern, outputs, answer):
    """-> True / False / None (skipped: pattern not in the tool output)"""
    if pattern.startswith("="):
        return pattern[1:].lower() in answer.lower()
    if pattern.startswith("any:"):
        hits = re.findall(pattern[4:], outputs, re.M)
        return None if not hits else any(present(h if isinstance(h, str) else h[0], answer) for h in hits)
    m = re.search(pattern, outputs, re.M)
    return None if not m else any(present(g, answer) for g in m.groups() if g)


def chat(url, key, messages, temp):
    body = {"messages": messages, "tools": TOOLS, "max_tokens": 600}
    if temp is not None:
        body["temperature"] = temp
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]


def run_case(i, case, url, key, temp):
    seed, calls, outputs = pick_seed(case, i), [], []
    messages = list(case.get("before", [])) + [{"role": "user", "content": case["q"]}]
    answer = ""
    for _ in range(4):
        msg = chat(url, key, messages, temp)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            answer = msg.get("content") or ""
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc["function"].get("arguments")}
            out = tool_output(name, case, seed)
            calls.append({"name": name, "args": args})
            outputs.append(out)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", name), "content": out})
    return score(case, calls, "\n".join(outputs), answer) | {"i": i, "q": case["q"], "calls": calls, "answer": answer}


def score(case, calls, outputs, answer):
    exp, called = expected(case), {c["name"] for c in calls}
    t = case["tool"]
    tool_ok = (not called) if t is None else (bool(called) and called <= exp) if isinstance(t, tuple) else called == exp
    arg_ok = True
    if case.get("arg"):
        vals = [str(v) for c in calls if c["name"] in exp for v in c["args"].values()]
        arg_ok = any(re.search(case["arg"], v, re.I) for v in vals)
    results = [check(p, outputs, answer) for p in case.get("expect", [])]
    return {"tool_ok": tool_ok, "arg_ok": arg_ok, "answer_ok": tool_ok and all(r is not False for r in results),
            "skipped_checks": sum(r is None for r in results), "narrated": bool(NARRATION.search(answer)),
            "empty": not answer.strip()}


def report(rows):
    groups = defaultdict(list)
    for r in rows:
        t = C.CASES[r["i"]]["tool"]
        groups["(follow-up)" if "before" in C.CASES[r["i"]] else "(no tool)" if t is None else "(multi)" if isinstance(t, list) else t if isinstance(t, str) else t[0]].append(r)
    pct = lambda rs, k: f"{100 * sum(r[k] for r in rs) / len(rs):3.0f}%"
    print(f"{'tool':24} {'n':>3} {'tool':>5} {'arg':>5} {'answer':>6} {'narr':>5}")
    for g in sorted(groups):
        rs = groups[g]
        print(f"{g:24} {len(rs):3} {pct(rs, 'tool_ok'):>5} {pct(rs, 'arg_ok'):>5} {pct(rs, 'answer_ok'):>6} {pct(rs, 'narrated'):>5}")
    false_calls = [r for r in rows if C.CASES[r["i"]]["tool"] is None and not r["tool_ok"]]
    print(f"{'ALL':24} {len(rows):3} {pct(rows, 'tool_ok'):>5} {pct(rows, 'arg_ok'):>5} {pct(rows, 'answer_ok'):>6} {pct(rows, 'narrated'):>5}"
          f"   tool calls on no-tool prompts: {len(false_calls)}, skipped checks: {sum(r['skipped_checks'] for r in rows)}")


def test():
    case = {"q": "x", "tool": "stack_media_library", "arg": "saltmarsh", "fx": {"title": "Saltmarsh", "kind": "show"},
            "expect": [r"(\d+) episodes in"]}
    out = tool_output("stack_media_library", case, 1)
    n = re.search(r"(\d+) episodes in", out).group(1)
    s = score(case, [{"name": "stack_media_library", "args": {"title": "Saltmarsh"}}], out, f"You have {n} episodes.")
    assert s["tool_ok"] and s["arg_ok"] and s["answer_ok"] and not s["narrated"], s
    s = score(case, [{"name": "stack_media_library", "args": {"title": "x"}}], out, "You have 999 episodes.")
    assert not s["arg_ok"] and not s["answer_ok"], s
    assert score({"q": "", "tool": None, "expect": []}, [], "", "hi")["tool_ok"]
    assert score({"q": "", "tool": ("a", "b"), "expect": []}, [{"name": "b", "args": {}}], "", "ok")["tool_ok"]
    assert not score({"q": "", "tool": ["a", "b"], "expect": []}, [{"name": "b", "args": {}}], "", "ok")["tool_ok"]
    assert present("2.7 GB", "about 2.7GB free") and not present("2.7 GB", "27 GB") and present("komga", "Komga uses most")
    assert NARRATION.search("The stack_system_status tool was used") and not NARRATION.search("Komga uses 476 MB.")
    seeds = [pick_seed(c, i) for i, c in enumerate(C.CASES)]
    bad = [C.CASES[i]["q"] for i, s in enumerate(seeds)
           if not all(re.search(p.removeprefix("any:"), "\n".join(tool_output(t, C.CASES[i], s) for t in sorted(expected(C.CASES[i]))), re.M)
                      for p in C.CASES[i].get("expect", []) if not p.startswith("="))]
    assert not bad, f"cases whose checks never match a fixture: {bad}"
    print(f"ok ({len(C.CASES)} cases)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("LLAMA_API_KEY", ""))
    ap.add_argument("--label", default="run")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--temp", type=float, default=None, help="default: the server's (0.7, as in the web UI)")
    ap.add_argument("--only", default=None, help="run only cases expecting this tool")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        test()
        sys.exit()
    todo = [(i, c) for i, c in enumerate(C.CASES) if not a.only or a.only in str(c["tool"])]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda ic: run_case(*ic, a.url, a.key, a.temp), todo))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{a.label}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report(rows)
