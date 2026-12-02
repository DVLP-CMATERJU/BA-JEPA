"""Regenerate the kaggle_tier*.py runners from _tier_template.py (only TIER and PART differ).

    python kaggle_tiers/make_tiers.py
"""
from pathlib import Path

here = Path(__file__).parent
t = (here / "_tier_template.py").read_text(encoding="utf-8").replace("\r\n", "\n")


def write(name, tier, part=""):
    (here / name).write_text(t.replace("__TIER__", tier).replace("__PART__", part),
                             encoding="utf-8", newline="\n")
    print("wrote", name)


for n in "123456":
    write(f"kaggle_tier{n}.py", n)
for part in ("1", "2", "3", "1b"):
    write(f"kaggle_tier6_part{part}.py", "6", part)
for part in "ABC":
    write(f"kaggle_tier7_{part}.py", "7", part)
