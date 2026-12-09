# draft_rank.py <url> <out.bin> <corpus.jsonl>...: rank the vocabulary by how often the model writes each token (draft_corpus.py's
# replies, tokenized by the server at <url>), most frequent first, then every unseen id in id order; written as 32-bit
# little-endian ids for LLMX_DRAFT_RANK. The end-of-turn, thinking and tool-call markers count once a reply that has them.
import json, struct, sys, urllib.request
from collections import Counter

URL, OUT, FILES = sys.argv[1], sys.argv[2], sys.argv[3:]

def tok(text):
    if not text: return []
    body = json.dumps({"text": text}).encode()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/tokenize", body, {"Content-Type": "application/json"}), timeout=120))
    return d["tokens"]

special = {k: tok(k) for k in ("<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>")}
for k, v in special.items():
    if len(v) != 1: sys.exit(f"{k} is not one token: {v}")
special = {k: v[0] for k, v in special.items()}
c = Counter(); replies = 0
for f in FILES:
    for line in open(f):
        r = json.loads(line); replies += 1
        c.update(tok(r["text"]))
        if r.get("reasoning"):
            c.update(tok(r["reasoning"])); c[special["<think>"]] += 1; c[special["</think>"]] += 1
        for call in r.get("calls", []):
            c.update(tok(call)); c[special["<tool_call>"]] += 1; c[special["</tool_call>"]] += 1
        c[special["<|im_end|>"]] += 1
total = sum(c.values())
vocab = 248320
ranked = [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])) if t < vocab]
seen = set(ranked)
ranked += [t for t in range(vocab) if t not in seen]
with open(OUT, "wb") as o:
    o.write(struct.pack(f"<{len(ranked)}I", *ranked))
cover = lambda n: sum(c[t] for t in ranked[:n]) / total
low = lambda n: sum(v for t, v in c.items() if t < n) / total
print(f"{replies} replies, {total} tokens, {len(seen)} distinct ids")
for n in (16384, 32768, 49152, 65536, 98304, 131072):
    print(f"top {n}: ranked covers {cover(n) * 100:.2f}%, ids below {n} cover {low(n) * 100:.2f}%")
