import re
from pathlib import Path
t = Path("sections/abstract.tex").read_text(encoding="utf-8")
t = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}|\\sloppy|\\fussy", "", t)
t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
t = re.sub(r"\\emph\{([^}]*)\}", r"\1", t)
t = re.sub(r"[{}]", " ", t)
t = t.replace("---", " ")
t = t.replace("\\,", " ")
words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", t)
print("word_count", len(words))
