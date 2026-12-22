import re
import unicodedata


def clean_text(text: str, keep_experience_numbers: bool = True) -> str:
    """
    Cleans and normalizes raw text from CVs and Job Descriptions.
    - Normalizes unicode characters
    - Converts to lowercase
    - Normalizes whitespace and linebreaks
    - Retains vital technical symbols like C++, C#, .NET, Node.js, CI/CD
    - Preserves experience numbers (e.g. '3+', '5 years', '2024')
    """
    if not text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKD", text)

    # Convert to lowercase
    text = text.lower()

    # Replace newlines/tabs with spaces
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Preserve '/' only inside word pairs (e.g., ci/cd, tcp/ip, pl/sql)
    text = re.sub(r"(?<!\w)/|/(?!\w)", " ", text)

    # Remove non-alphanumeric except technical chars (+, #, ., -, /)
    text = re.sub(r"[^\w\s\+\#\.\-\/]", " ", text)

    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_skill_name(skill: str) -> str:
    """
    Normalizes skill string for consistent matching across variants.
    """
    skill = skill.lower().strip()
    skill = re.sub(r"\s+", " ", skill)
    return skill
