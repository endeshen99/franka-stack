#!/usr/bin/env python3
"""Follow the agent's decisions live: tail the newest wire capture under logs/bench/wire and print each model
call's tool calls with their notes (what the user is meant to read). Usage: .venv312/bin/python scripts/agent_tail.py
[LOG_DIR]. Read-only; safe anywhere. Next run: -P transcript_echo=true prints the same to terminal 2's stderr."""
import glob, json, os, sys, time

root = sys.argv[1] if len(sys.argv) > 1 else "logs/bench/wire"


def newest():
    files = glob.glob(os.path.join(root, "*", "*", "calls.jsonl"))
    return max(files, key=os.path.getmtime) if files else None


def show(n, rec):
    t = time.strftime("%H:%M:%S", time.localtime(rec.get("t") or rec.get("response", {}).get("created") or time.time()))
    resp = rec.get("response") or {}
    for ch in resp.get("choices", []):
        msg = ch.get("message", {})
        if msg.get("content"):
            print(f"{t} #{n} says: {msg['content'][:400]}")
        for tc in msg.get("tool_calls", []) or []:
            fn = tc["function"]
            try:
                args = json.loads(fn["arguments"])
            except Exception:
                args = {"raw": fn["arguments"]}
            note = args.pop("note", None) or args.pop("reason", None) or args.pop("summary", None)
            print(f"{t} #{n} {fn['name']} {json.dumps(args)}" + (f"\n          {note}" if note else ""))
    u = resp.get("usage")
    if u:
        print(f"          [{u.get('prompt_tokens')} in / {u.get('completion_tokens')} out]")
    if rec.get("status") not in (None, 200):
        print(f"{t} #{n} HTTP {rec.get('status')}: {str(rec.get('error') or rec.get('response'))[:300]}")
    sys.stdout.flush()


path, pos, n = None, 0, 0
while True:
    p = newest()
    if p != path:
        path, pos, n = p, 0, 0
        print(f"--- following {path}")
    if path:
        with open(path) as f:
            f.seek(pos)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n += 1
                try:
                    show(n, json.loads(line))
                except Exception as e:
                    print(f"#{n}: unreadable line ({e})")
            pos = f.tell()
    time.sleep(1.0)
