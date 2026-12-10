#!/usr/bin/env python3
"""Check the hash chain of a broker ledger.
    python3 analysis/verify_ledger.py <session>/broker/ledger.jsonl
Each entry stores `prev` (the hash of the entry before it) and `hash` = sha256 of the entry without `hash`, as JSON with
sorted keys. Prints how many entries match their hash and how many links are intact."""
import hashlib, json, sys
ok = links = n = 0; prev = None
for line in open(sys.argv[1]):
    e = json.loads(line); n += 1; h = e.pop("hash", None)
    good = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest() == h
    ok += good; links += prev is None or e.get("prev") == prev
    if not good: print("entry", n, e.get("type"), e.get("rid"), "does not match its hash")
    prev = h
print(f"{n} entries, {ok} match their hash, {links} links intact")
