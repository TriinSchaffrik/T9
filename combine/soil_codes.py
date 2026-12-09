import re

import pandas as pd

def match_code(raw, codes):
    if raw is None or pd.isna(raw):
        return None
    s = (str(raw).replace("’", "'").replace("‘", "'").replace("´", "'").replace("`", "'")
         .replace("”", "''").replace("“", "''").replace('"', "''"))
    s = re.split(r"[/,;+]", re.sub(r"\s+", "", s))[0]   # dominant part of a complex
    s = re.sub(r"^L0", "Lo", s)                            # typo
    if s in codes:
        return s
    same_case = [c for c in codes if c.lower() == s.lower()]  # ArV -> Arv
    if len(same_case) == 1:
        return same_case[0]
    s = re.sub(r"\([^)]*\)?", "", "".join(ch for ch in s if ord(ch) < 128))  # font artefacts, (g), (1)
    for n in range(len(s), 0, -1):                         # longest known code at the start
        if s[:n] in codes and not (n < len(s) and s[n - 1] == "'" and s[n] == "'"):
            return s[:n]
    return None
