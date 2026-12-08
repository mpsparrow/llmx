#!/usr/bin/env python3
"""toolloop.py <base url> [rounds]: a chat with a tool loop as Open WebUI runs it (native function calling): each round the model
asks for a search, the call and a ~3k-character result are appended, and the next request sends the whole history again.
Prints each request's prompt tokens, reused tokens (from the server's usage, else the log) and time to the reply."""
import json, sys, time, urllib.request

URL = sys.argv[1].rstrip("/") + "/v1/chat/completions"
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TOOLS = [{"type": "function", "function": {"name": "search", "description": "Search the web; returns titles, URLs and snippets.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
SYSTEM = "You are a research assistant. Use the search tool for every fact you need; one search per step.\n" + "Background notes: " + " ".join(f"note {i} about methodology and sources." for i in range(400))
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Compare the history, design and current use of lighthouses in Scotland, Norway, Japan, Chile and Canada. Search each country separately."}]

def post(body):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

def result(q, n):
    return "\n\n".join(f"{i}. {q} - result {i}\n   https://example.org/{n}/{i}\n   " + (f"Snippet about {q}: " + "the keepers, lenses, towers and automation dates. " * 6) for i in range(1, 9))

for n in range(ROUNDS):
    t = time.time()
    d = post({"model": "x", "messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 400, "reasoning_effort": "off"})
    dt = time.time() - t
    m = d["choices"][0]["message"]; u = d.get("usage", {})
    reused = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    calls = m.get("tool_calls") or []
    print(f"round {n}: prompt {u.get('prompt_tokens')} reused {reused} time {dt:.1f}s tool_calls {len(calls)}", flush=True)
    if not calls:
        break
    msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
    for c in calls:
        q = json.loads(c["function"]["arguments"]).get("query", "?")
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result(q, n)})
