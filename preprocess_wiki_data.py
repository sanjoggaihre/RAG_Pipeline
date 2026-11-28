import re
import unicodedata
from pathlib import Path

text = Path("data/text_files/original_wiki_data.txt").read_text(encoding="utf-8")

# 1. Normalize Unicode characters
text = unicodedata.normalize("NFKC", text)

# 2. Remove citation numbers and footnote markers
text = re.sub(r"\[(?:\d+|[a-zA-Z]+)\]", "", text)

# 3. Remove Nepali (Devanagari) script
text = re.sub(r"[\u0900-\u097F]+", "", text)

# 4. Remove Wikipedia navigation lines
text = re.sub(
    r"^(Main articles?|See also|Further information):.*$",
    "",
    text,
    flags=re.MULTILINE
)

# 5. Remove empty parentheses
text = re.sub(r"\(\s*\)", "", text)

# 6. Normalize spaces
text = re.sub(r"[ \t]+", " ", text)

# 7. Remove unnecessary spaces before punctuation
text = re.sub(r"\s+([,.;:])", r"\1", text)

# 8. Normalize blank lines
text = re.sub(r"\n{3,}", "\n\n", text)

# 9. Remove leading and trailing whitespace
text = text.strip()

# 10. Save cleaned document
Path("data/text_files/Nepal_cleaned.txt").write_text(
    text,
    encoding="utf-8"
)