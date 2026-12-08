#!/usr/bin/env python3
"""examples.jsonl -> sft.jsonl of {"prompt", "completion"} rendered by llama-server's own chat template.

Uses /apply-template of a llama-server running the same GGUF (the laptop one), so the training text is
byte-for-byte what the Pi's server feeds the model. One sample per assistant turn, each with the exact
prompt the model sees at that moment (the generation prompt has an empty <think></think> that the
history rendering drops, so turns can't simply be cut out of one long render).
  python3 train/render.py [--url http://127.0.0.1:8090] [--data examples.jsonl --out sft.jsonl]
"""
import argparse, json, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = json.load(open(os.path.join(HERE, "..", "eval", "tools.json")))
THINK = "<think>\n\n</think>\n\n"
END = "<|im_end|>"


def template(url, msgs, gen, tools=True):
    body = {"messages": msgs, "tools": TOOLS if tools else [], "add_generation_prompt": gen, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/apply-template", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["prompt"]


def samples(url, ex):
    """one sample per assistant turn, each with the exact prompt the model sees then"""
    m, out = ex["messages"], []
    t = ex.get("tools", True)  # False: no tool schemas in the prompt (summary adapter, like digest.py's requests)
    full = template(url, m, False, t)
    for i, msg in enumerate(m):
        if msg["role"] != "assistant":
            continue
        prompt = template(url, m[:i], True, t)
        if msg.get("tool_calls"):  # cut the call's rendering out of the full conversation
            base = prompt.removesuffix(THINK)
            assert full.startswith(base), ex["id"]
            call = full[len(base):]
            out.append({"id": f"{ex['id']}#{i}call", "prompt": prompt, "completion": call[:call.index(END) + len(END)]})
        else:
            assert full.startswith(prompt.removesuffix(THINK)) or i == len(m) - 1, ex["id"]
            out.append({"id": f"{ex['id']}#{i}answer", "prompt": prompt, "completion": msg["content"] + END})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--data", default="examples.jsonl", help="in train/data/")
    ap.add_argument("--out", default="sft.jsonl", help="in train/data/")
    a = ap.parse_args()
    exs = [json.loads(l) for l in open(os.path.join(HERE, "data", a.data))]
    with ThreadPoolExecutor(8) as ex:
        rows = [s for ss in ex.map(lambda e: samples(a.url, e), exs) for s in ss]
    random.Random(0).shuffle(rows)
    with open(os.path.join(HERE, "data", a.out), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    calls = [r for r in rows if r["id"].endswith("call")]
    print(f"{len(exs)} examples -> {len(rows)} samples ({len(calls)} tool-call turns)")
    print("sample tool call:", calls[0]["completion"] if calls else "-")
