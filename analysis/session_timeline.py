#!/usr/bin/env python3
"""Turn a Codex session log (rollout-*.jsonl) into a compact timeline: what the agent wrote (commentary / final
messages), which commands it ran and what came back. Reasoning items are encrypted in the log and are only counted.
    python3 session_timeline.py <rollout.jsonl> <out.json> [--print]
"""
import json, sys, re
from datetime import datetime, timedelta, timezone

def ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None

def text_of(content):
    out = []
    for c in content or []:
        if isinstance(c, dict) and c.get("type") in ("output_text", "input_text", "text"):
            out.append(c.get("text", ""))
    return "\n".join(out)

def main():
    src, dst = sys.argv[1], sys.argv[2]
    ev, n_reason, calls = [], 0, {}
    for line in open(src, errors="ignore"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("type") != "response_item":
            continue
        p, t = d.get("payload") or {}, ts(d.get("timestamp", ""))
        k = p.get("type")
        if k == "reasoning":
            n_reason += 1
        elif k == "message" and p.get("role") == "assistant":
            ev.append({"t": t.isoformat() if t else None, "kind": "say", "phase": p.get("phase"), "text": text_of(p.get("content"))})
        elif k == "message" and p.get("role") == "user":
            ev.append({"t": t.isoformat() if t else None, "kind": "user", "text": text_of(p.get("content"))[:4000]})
        elif k in ("custom_tool_call", "function_call", "local_shell_call"):
            inp = p.get("input") or p.get("arguments") or ""
            if not isinstance(inp, str):
                inp = json.dumps(inp)
            e = {"t": t.isoformat() if t else None, "kind": "run", "tool": p.get("name"), "input": inp}
            calls[p.get("call_id")] = e
            ev.append(e)
        elif k in ("custom_tool_call_output", "function_call_output", "local_shell_call_output"):
            out = p.get("output")
            if isinstance(out, list):
                out = text_of(out)
            elif not isinstance(out, str):
                out = json.dumps(out)
            e = calls.get(p.get("call_id"))
            if e is not None:
                e["output"] = out[:6000]
                e["t_done"] = t.isoformat() if t else None
    json.dump({"source": src.split("/")[-1], "n_reasoning_items": n_reason, "events": ev}, open(dst, "w"), ensure_ascii=False, indent=1)
    says = [e for e in ev if e["kind"] == "say"]; runs = [e for e in ev if e["kind"] == "run"]
    print(f"{len(ev)} events: {len(says)} messages, {len(runs)} tool calls, {n_reason} reasoning items")
    if "--print" in sys.argv:
        for e in ev:
            hhmm = (e["t"] or "")[11:19]
            if e["kind"] == "say":
                print(f"[{hhmm}] SAY  {e['text'][:420]!r}")
            elif e["kind"] == "run":
                cmd = e["input"]
                m = re.search(r'cmd:\s*"((?:[^"\\]|\\.)*)"', cmd)
                cmd = (m.group(1) if m else cmd).replace("\\n", " ; ")[:150]
                print(f"[{hhmm}] RUN  {cmd!r}")

if __name__ == "__main__":
    main()
