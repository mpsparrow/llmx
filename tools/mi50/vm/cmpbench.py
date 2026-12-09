# cmpbench.py <url> <label> [runs] [long sizes...]: the same requests against any OpenAI-compatible server (llmx or Ruby):
# prose / code replies (512 tokens max, greedy, thinking off), a fresh 12.7k prompt + 128 out, then long prompts.
# Rates from the server's own timings (predicted_per_second; prompt_n / prompt_ms).
import json, statistics, sys, time, urllib.request
sys.path.insert(0, "/home/user/bench")
import bench
URL, LABEL = sys.argv[1], sys.argv[2]
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
LONGS = [int(x) for x in sys.argv[4:]]

def chat(msg, n, think=False):
    body = {"model": "x", "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1,
            "reasoning_effort": "off" if not think else "high", "chat_template_kwargs": {"enable_thinking": think},
            "ignore_eos": True, "cache_prompt": True, "messages": [{"role": "user", "content": msg}]}
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions",
                  json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    t = d.get("timings") or {}
    pr = t.get("prompt_per_second") or (t["prompt_n"] / t["prompt_ms"] * 1e3 if t.get("prompt_ms") else 0)
    return {"tg": t.get("predicted_per_second", 0), "pp": pr, "n": t.get("predicted_n") or d["usage"]["completion_tokens"],
            "pn": t.get("prompt_n"), "wall": time.time() - t0, "acc": t.get("draft_accepted_per_cycle") or t.get("kept"),
            "text": (d["choices"][0]["message"].get("content") or "")}

chat("hi", 8); chat(bench.PROSE, 64)
res = {"prose": [], "code": [], "pp12k": [], "tg12k": []}; n = {"prose": [], "code": []}; samples = {}
for _ in range(RUNS):
    for k, m in (("prose", bench.PROSE), ("code", bench.CODE)):
        r = chat(m, 512); res[k].append(r["tg"]); n[k].append(r["n"]); samples[k] = r["text"][:100]
    r = chat(f"[run {time.time()}]\n" + bench.LONG, 128); res["pp12k"].append(r["pp"]); res["tg12k"].append(r["tg"])
print(LABEL, {k: round(statistics.median(v), 1) for k, v in res.items()}, "lens", n, flush=True)
print(LABEL, "raw", {k: [round(x, 1) for x in v] for k, v in res.items()}, flush=True)
print(LABEL, "samples", samples, flush=True)
words = bench.LONG.split()
for L in LONGS:
    # about L tokens of the long text repeated, a fresh prefix so nothing is reused
    reps = []
    toks_per_word = 1.35
    need = int(L / toks_per_word)
    while sum(len(x) for x in reps) < need: reps.append(words)
    text = " ".join(w for r in reps for w in r)[: need * 6]
    msg = f"[run {time.time()}]\n" + " ".join(text.split()[:need]) + "\n\nSummarize the text above in three sentences."
    r = chat(msg, 128)
    print(LABEL, f"long {r['pn']} tokens: read {r['pp']:.0f} tok/s ({r['pn'] / max(r['pp'], 1e-9):.0f} s), then {r['tg']:.1f} tok/s", flush=True)
