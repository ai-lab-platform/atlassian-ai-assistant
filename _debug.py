import re
q = "show all in progress jiras"
patterns = [
    r"(?:assigned to|assignee|owned by|owner)\s+([a-z0-9._-]+)",
    r"([a-z0-9._-]+)'?s\s+(?:jiras?|tickets?|issues?|tasks?|stories?|bugs?)",
    r"(?:jiras?|tickets?|issues?|tasks?|stories?|bugs?)\s+(?:for|of|by)\s+([a-z0-9._-]+)",
    r"\bfor\s+([a-z0-9._-]+)\s*[?.]?\s*$",
    r"what\s+(?:is|does|are|has)\s+([a-z0-9._-]+)\s+(?:working on|assigned|owns?|done|created|reported)",
]
for i, p in enumerate(patterns):
    m = re.search(p, q)
    print(f"Pattern {i}: {m.group(0) if m else None} -> captured: {m.group(1) if m else None}")
