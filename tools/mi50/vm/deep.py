# deep.py <url> <label> <tokens>: a fresh ~<tokens> prompt (summary, 128 out), then a code reply (512 out) with it as history,
# greedy; then the server price table of every band (ms a pass by rows) and drafting by position.
import json, sys, time, urllib.request
sys.path.insert(0, "/home/user/bench")
import bench
URL, LABEL, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
def chat(msgs, n):
    body = {"model": "x", "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True, "cache_prompt": True, "messages": msgs}
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    t = d.get("timings") or {}
    return t, d["choices"][0]["message"].get("content") or ""
words = bench.LONG.split(); need = int(L / 1.35); reps = []
while sum(len(x) for x in reps) < need: reps.append(words)
text = " ".join(w for r in reps for w in r)
msgs = [{"role": "user", "content": f"[run {time.time()}]\n" + " ".join(text.split()[:need]) + "\n\nSummarize the text above in three sentences."}]
t, a = chat(msgs, 128)
print(LABEL, f"prompt {t.get('prompt_n')} read {t.get('prompt_per_second', 0):.0f} tok/s, summary {t.get('predicted_per_second', 0):.1f} tok/s", flush=True)
msgs += [{"role": "assistant", "content": a}, {"role": "user", "content": bench.CODE}]
t, a = chat(msgs, 512)
print(LABEL, f"code after it: {t.get('predicted_per_second', 0):.1f} tok/s ({t.get('predicted_n')} tokens), reread {t.get('prompt_n')}", flush=True)
d = json.load(urllib.request.urlopen(URL + "/v1/health"))
for s in d["service"]["stages"]:
    for p in s["prices"]["decode"]: print(LABEL, "band", p["band"], p["rows"], [round(x, 2) for x in p["ms"]], p["samples"])
print(LABEL, "drafting", json.dumps(d["drafting"]["since_start"]["by_position"]))
