# draft_corpus.py <url> <out.jsonl> [n_prompts]: the model's own replies to varied requests (code in many languages, prose,
# structured output, tool calls, thinking on and off), sampled at temperature 0.7, one JSON line a reply with its text and
# reasoning, for draft_rank.py. The requests are generated from fixed lists with a fixed seed, so a rerun asks the same.
import json, random, sys, time, urllib.request

URL, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rng = random.Random(1209)

LANGS = ["Python", "JavaScript", "TypeScript", "Rust", "Go", "C", "C++", "Java", "Bash", "SQL", "HTML and CSS", "Nix",
         "a docker-compose YAML file", "a Dockerfile", "Lua", "PowerShell", "C#", "Kotlin", "Ruby", "PHP"]
CODE_TASKS = [
    "Write a function that parses a CSV file and returns the rows grouped by a column, with error handling.",
    "Implement a thread-safe bounded queue with blocking put and get.",
    "Write a small HTTP client that retries with exponential backoff and a timeout.",
    "Implement a trie with insert, search and prefix listing, with unit tests.",
    "Write a command-line tool that walks a directory tree and reports the largest files.",
    "Implement Dijkstra's shortest path on an adjacency list and show an example.",
    "Write a rate limiter using the token bucket algorithm.",
    "Refactor this into smaller functions and explain the changes: a 60-line function that reads config, validates it, connects to a database and runs migrations.",
    "Write a parser for simple arithmetic expressions with + - * / and parentheses.",
    "Implement a simple key-value store that persists to disk with a write-ahead log.",
    "Write a script that backs up a directory to a timestamped tar.gz and deletes backups older than 7 days.",
    "Implement binary search and explain its edge cases.",
    "Write a REST API endpoint for creating and listing todo items, with validation.",
    "Write a function that merges overlapping intervals.",
    "Implement an LRU cache and explain its complexity.",
    "Write a small state machine for a traffic light controller.",
    "Write a function to deduplicate a list of records by email, keeping the newest.",
    "Find and fix the bug: a loop that removes items from a list while iterating over it.",
    "Write a program that reads JSON logs from stdin and prints a per-minute error count.",
    "Write a configuration for a reverse proxy with TLS and two backends.",
]
PROSE = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how public-key cryptography works to a curious teenager.",
    "Write a persuasive essay on why cities should invest in bike lanes.",
    "Summarize the causes and consequences of the French Revolution.",
    "Explain the difference between TCP and UDP with examples.",
    "Write a polite email declining a meeting invitation and proposing another time.",
    "Describe how a refrigerator works.",
    "Write a product comparison of three types of home routers for a non-technical reader.",
    "Explain what a mixture-of-experts language model is and why it is efficient.",
    "Give a step-by-step guide to setting up a home media server.",
    "Write a recipe for a vegetarian lasagna with tips.",
    "Explain how vaccines train the immune system.",
    "Write a cover letter for a junior software engineer position.",
    "Describe the history of the printing press and its effects on Europe.",
    "Explain Kubernetes pods, deployments and services with an analogy.",
    "Write a travel itinerary for three days in Kyoto.",
    "Explain the basics of personal budgeting and the 50/30/20 rule.",
    "Write a poem about autumn in a mountain town.",
    "Explain how GPUs differ from CPUs and why they suit neural networks.",
    "Describe the water cycle for a middle school class.",
    "Compare ZFS and Btrfs for a home server.",
    "Explain what DNS is and walk through a lookup.",
    "Write meeting notes from a fictional project kickoff with action items.",
    "Explain the rules of chess briefly and give opening advice.",
    "Write a troubleshooting guide for a Wi-Fi connection that keeps dropping.",
]
STRUCT = [
    "List ten common Linux commands with a one-line description each, as a markdown table.",
    "Return a JSON object describing a fictional book with title, author, year, genres and a short summary.",
    "Make a markdown table comparing five programming languages by typing, speed and typical use.",
    "Give a numbered checklist for securing a new Ubuntu server.",
    "Produce a YAML configuration for a CI pipeline that tests, builds and deploys a web app.",
    "Write a bulleted summary of the pros and cons of remote work.",
]
TOOLS = [
    {"type": "function", "function": {"name": "web_search", "description": "Search the web.", "parameters": {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}}, "required": ["queries"]}}},
    {"type": "function", "function": {"name": "read_page", "description": "Read a web page as text.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in a terminal and return its output.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
]
TOOL_ASKS = [
    "What is the latest stable Linux kernel version? Look it up.",
    "Check how much free disk space this machine has and which directories are largest.",
    "Find recent reviews of the Framework 13 laptop and summarize them.",
    "Create a Python script hello.py that prints the date, then run it.",
    "Search for the current weather in Oslo.",
    "List the running docker containers and their uptime.",
    "Write a README.md for a small CLI tool called logtail, then show it.",
    "Find the population of Canada and compare it with Australia.",
]

def ask():
    k = rng.random()
    think = rng.random() < 0.3
    if k < 0.45:
        lang = rng.choice(LANGS)
        msg = f"In {lang}: {rng.choice(CODE_TASKS)}"
        return {"messages": [{"role": "user", "content": msg}]}, think, 700
    if k < 0.78:
        return {"messages": [{"role": "user", "content": rng.choice(PROSE)}]}, think, 600
    if k < 0.88:
        return {"messages": [{"role": "user", "content": rng.choice(STRUCT)}]}, think, 500
    return {"messages": [{"role": "user", "content": rng.choice(TOOL_ASKS)}], "tools": TOOLS}, think, 400

def post(path, body, timeout=900):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout))

with open(OUT, "a") as out:
    t0 = time.time(); total = 0
    for i in range(N):
        body, think, n = ask()
        body.update({"model": "x", "max_tokens": n, "temperature": 0.7, "top_p": 0.95, "seed": i,
                     "reasoning_effort": "high" if think else "off", "chat_template_kwargs": {"enable_thinking": think}})
        try:
            d = post("/v1/chat/completions", body)
        except Exception as e:
            print("error", i, e, flush=True); continue
        m = d["choices"][0]["message"]
        calls = [json.dumps(c.get("function", {}), ensure_ascii=False) for c in (m.get("tool_calls") or [])]
        rec = {"i": i, "think": think, "text": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "calls": calls,
               "n": d.get("usage", {}).get("completion_tokens", 0)}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        total += rec["n"]
        if i % 10 == 0: print(f"{i} {total} tokens {time.time() - t0:.0f} s", flush=True)
    print("corpus done", total, flush=True)
