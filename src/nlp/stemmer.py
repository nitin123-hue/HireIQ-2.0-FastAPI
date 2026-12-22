import re
from typing import List, Set

# Technical terms and acronyms that must NEVER be stemmed or truncated
TECHNICAL_PROTECTED_TERMS: Set[str] = {
    "python", "tensorflow", "pytorch", "react", "aws", "sql", "docker", 
    "kubernetes", "linux", "html", "css", "javascript", "typescript", 
    "pandas", "numpy", "git", "github", "gitlab", "c++", "c#", ".net", 
    "node.js", "nodejs", "ci/cd", "bash", "spark", "hadoop", "azure", 
    "gcp", "tableau", "scikit-learn", "keras", "redis", "mongodb", 
    "postgresql", "mysql", "graphql", "kafka", "flask", "django", 
    "fastapi", "spring", "angular", "vue", "rest", "api", "json", "xml",
    "nosql", "devops", "mlops", "nlp", "llm", "bert", "lstm", "cnn", "rnn"
}

class CustomPorterStemmer:
    """
    Academic Implementation: Rule-Based Porter-Style Stemming Algorithm from Scratch.
    
    Reduces inflectional and derivational forms of words toward a common morphological root.
    Strictly avoids external NLP libraries (e.g. nltk, spaCy, Snowball).
    
    Preserves specialized technical terminology, programming languages, and industry abbreviations.
    
    Mathematical & Linguistic Foundations:
      - Consonant / Vowel classification: c, v
      - Measure m: [C](VC)^m[V] represents word syllable structure
      - Step 1a: Plurals and inflectional endings (e.g. 'sses' -> 'ss', 'ies' -> 'i')
      - Step 1b: Past tense and continuous aspects ('ed', 'ing' -> stem)
      - Step 1c: Terminal 'y' normalization
      - Step 2-4: Suffix reduction (e.g. 'developer' -> 'develop', 'managing' -> 'manage')
      - Step 5: Terminal 'e' and double consonant cleanup
    """
    def __init__(self, protected_terms: Set[str] = None):
        self.protected_terms = protected_terms or TECHNICAL_PROTECTED_TERMS

    def _is_consonant(self, word: str, i: int) -> bool:
        letter = word[i]
        if letter in "aeiou":
            return False
        if letter == "y":
            if i == 0:
                return True
            return not self._is_consonant(word, i - 1)
        return True

    def _measure(self, stem: str) -> int:
        """
        Calculates the measure m of a stem according to Porter's formulation:
        [C](VC)^m[V]
        """
        if not stem:
            return 0
        
        # Build pattern of C and V
        pattern = []
        for i in range(len(stem)):
            pattern.append("c" if self._is_consonant(stem, i) else "v")
            
        # Count 'vc' occurrences
        pattern_str = "".join(pattern)
        # Squash consecutive duplicates
        compact = re.sub(r"c+", "c", pattern_str)
        compact = re.sub(r"v+", "v", compact)
        
        m = compact.count("vc")
        return m

    def _contains_vowel(self, stem: str) -> bool:
        for i in range(len(stem)):
            if not self._is_consonant(stem, i):
                return True
        return False

    def _ends_double_consonant(self, stem: str) -> bool:
        if len(stem) < 2:
            return False
        if stem[-1] == stem[-2] and self._is_consonant(stem, len(stem) - 1):
            return True
        return False

    def _cvc(self, stem: str) -> bool:
        """
        Returns True if stem ends with consonant-vowel-consonant,
        where the final consonant is not w, x, or y.
        """
        if len(stem) < 3:
            return False
        l1, l2, l3 = len(stem) - 3, len(stem) - 2, len(stem) - 1
        if self._is_consonant(stem, l1) and not self._is_consonant(stem, l2) and self._is_consonant(stem, l3):
            if stem[l3] not in "wxy":
                return True
        return False

    def stem(self, word: str) -> str:
        """
        Stems a single word string.
        """
        if not word or len(word) <= 2:
            return word

        w = word.lower().strip()
        
        # Protection check: technical terms & abbreviations
        if w in self.protected_terms:
            return w

        # Non-alphabetic tokens (e.g. c++, c#, .net) return unmodified
        if not w.isalpha():
            return w

        # --- Step 1a: Plurals and S-endings ---
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith("ies"):
            w = w[:-2]
        elif w.endswith("ss"):
            pass
        elif w.endswith("s"):
            w = w[:-1]

        # --- Step 1b: -eed, -ed, -ing ---
        step1b_extra = False
        if w.endswith("eed"):
            stem = w[:-3]
            if self._measure(stem) > 0:
                w = stem + "ee"
        elif w.endswith("ed"):
            stem = w[:-2]
            if self._contains_vowel(stem):
                w = stem
                step1b_extra = True
        elif w.endswith("ing"):
            stem = w[:-3]
            if self._contains_vowel(stem):
                w = stem
                step1b_extra = True

        if step1b_extra:
            if w.endswith("at") or w.endswith("bl") or w.endswith("iz"):
                w = w + "e"
            elif self._ends_double_consonant(w) and not (w.endswith("l") or w.endswith("s") or w.endswith("z")):
                w = w[:-1]
            elif self._measure(w) == 1 and self._cvc(w):
                w = w + "e"

        # --- Step 1c: -y normalization ---
        if w.endswith("y"):
            stem = w[:-1]
            if self._contains_vowel(stem):
                w = stem + "i"

        # --- Step 2: Derivational suffixes ---
        step2_rules = [
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
            ("anci", "ance"), ("izer", "ize"), ("abli", "able"),
            ("alli", "al"), ("entli", "ent"), ("eli", "e"),
            ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
            ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
            ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
            ("iviti", "ive"), ("biliti", "ble")
        ]
        for suffix, replacement in step2_rules:
            if w.endswith(suffix):
                stem = w[:-len(suffix)]
                if self._measure(stem) > 0:
                    w = stem + replacement
                break

        # --- Step 3: Further suffix reductions ---
        step3_rules = [
            ("icate", "ic"), ("ative", ""), ("alize", "al"),
            ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")
        ]
        for suffix, replacement in step3_rules:
            if w.endswith(suffix):
                stem = w[:-len(suffix)]
                if self._measure(stem) > 0:
                    w = stem + replacement
                break

        # --- Step 4: Suffix stripping (e.g. developer -> develop, experienced -> experi) ---
        step4_suffixes = [
            "al", "ance", "anc", "ence", "enc", "er", "ic", "able", "ible", "ant",
            "ement", "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize"
        ]
        for suffix in step4_suffixes:
            if w.endswith(suffix):
                stem = w[:-len(suffix)]
                if self._measure(stem) > 1:
                    w = stem
                break

        # Special recruitment/software root normalizing:
        # e.g., 'developer' -> stem 'develop', 'programming' -> 'program'
        if w.endswith("develop"):
            w = "develop"

        # --- Step 5a: Cleanup terminal 'e' ---
        if w.endswith("e"):
            stem = w[:-1]
            m = self._measure(stem)
            if m > 1 or (m == 1 and not self._cvc(stem)):
                w = stem

        # --- Step 5b: Cleanup double 'l' ---
        if self._measure(w) > 1 and self._ends_double_consonant(w) and w.endswith("l"):
            w = w[:-1]

        return w

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """
        Stems a sequence of tokenized words.
        """
        return [self.stem(tok) for tok in tokens if tok]

# Module-level singleton and helper functions
_default_stemmer = CustomPorterStemmer()

def stem(word: str) -> str:
    """Stem a single word using the custom Porter stemmer."""
    return _default_stemmer.stem(word)

def stem_tokens(tokens: List[str]) -> List[str]:
    """Stem a list of tokens using the custom Porter stemmer."""
    return _default_stemmer.stem_tokens(tokens)
