"""NLP-powered FAQ matching engine using NLTK preprocessing and TF-IDF cosine similarity."""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
LOCAL_NLTK_DIR = BASE_DIR / "nltk_data"
DEFAULT_FAQS_PATH = BASE_DIR / "faqs.json"

# Prioritize local workspace nltk_data so corpora stay self-contained.
if str(LOCAL_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(LOCAL_NLTK_DIR))

CONTRACTIONS: dict[str, str] = {
    "won't": "will not",
    "can't": "cannot",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "couldn't": "could not",
    "i'm": "i am",
    "you're": "you are",
    "it's": "it is",
    "what's": "what is",
    "where's": "where is",
    "how's": "how is",
    "i've": "i have",
    "i'll": "i will",
}

GREETING_TERMS = {
    "hi",
    "hello",
    "hey",
    "hiya",
    "greetings",
    "good morning",
    "good afternoon",
    "good evening",
}

THANKS_TERMS = {
    "thanks",
    "thank you",
    "thank",
    "thx",
    "ty",
    "appreciate it",
}

GOODBYE_TERMS = {
    "bye",
    "goodbye",
    "see you",
    "exit",
    "quit",
}

# Preserve negations so phrases like "not charging" retain critical intent.
KEEP_STOPWORDS = {"no", "not", "nor"}

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in",
    "is", "it", "its", "me", "my", "of", "on", "or", "our", "please", "she",
    "so", "that", "the", "their", "them", "there", "these", "they", "this",
    "to", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
}

_FALLBACK_TOKENIZER = RegexpTokenizer(r"[a-z0-9]+")

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _format_number(value: float) -> str:
    """Format numeric results cleanly without floating-point noise."""
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _eval_ast_node(node: ast.AST) -> float:
    """Safely evaluate an arithmetic AST node without allowing arbitrary code."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError("Only numeric constants are supported.")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1_000_000):
            raise ValueError("Exponent is too large to calculate safely.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError("Unsupported arithmetic expression.")


def _safe_eval_arithmetic(expr: str) -> float:
    if len(expr) > 200:
        raise ValueError("Expression is too long.")
    tree = ast.parse(expr, mode="eval")
    return _eval_ast_node(tree)


def ensure_nltk_resources(download_missing: bool = True) -> dict[str, bool]:
    """Verify required NLTK corpora are available in ./nltk_data, downloading if allowed."""
    LOCAL_NLTK_DIR.mkdir(parents=True, exist_ok=True)
    required = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    status: dict[str, bool] = {}
    for pkg, resource_path in required.items():
        try:
            nltk.data.find(resource_path, paths=[str(LOCAL_NLTK_DIR)])
            status[pkg] = True
        except LookupError:
            if download_missing:
                try:
                    downloaded = nltk.download(
                        pkg, download_dir=str(LOCAL_NLTK_DIR), quiet=True
                    )
                    status[pkg] = bool(downloaded)
                except Exception:
                    status[pkg] = False
            else:
                try:
                    nltk.data.find(resource_path)
                    status[pkg] = True
                except LookupError:
                    status[pkg] = False
    return status


@dataclass
class PreprocessedQuery:
    """Intermediate and final artifacts from the NLTK preprocessing pipeline."""

    original: str
    normalized: str
    tokens: list[str]
    filtered_tokens: list[str]
    lemmatized_tokens: list[str]
    cleaned_text: str


class FAQChatbotEngine:
    """FAQ retrieval chatbot using NLTK preprocessing, TF-IDF cosine similarity, and intent matching."""

    def __init__(
        self,
        faqs_path: Path | str = DEFAULT_FAQS_PATH,
        similarity_threshold: float = 0.16,
        download_nltk: bool = True,
    ) -> None:
        self.faqs_path = Path(faqs_path)
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()
        self.nltk_status = ensure_nltk_resources(download_missing=download_nltk)
        self._lemmatizer = WordNetLemmatizer()
        self._stopwords = self._load_stopwords()
        self.faqs: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._faq_matrix = None
        self._faq_token_sets: list[set[str]] = []
        self.reload()

    def _load_stopwords(self) -> set[str]:
        try:
            words = set(stopwords.words("english"))
        except (LookupError, PermissionError, OSError):
            words = set(FALLBACK_STOPWORDS)
        return words - KEEP_STOPWORDS

    def _expand_contractions(self, text: str) -> str:
        lowered = text.lower()
        for contraction, expanded in CONTRACTIONS.items():
            lowered = re.sub(rf"\b{re.escape(contraction)}\b", expanded, lowered)
        return lowered

    def preprocess(self, text: str) -> PreprocessedQuery:
        """Clean, tokenize, remove stopwords, and lemmatize input text using NLTK."""
        normalized = self._expand_contractions(text.strip())
        # Keep alphanumeric characters and spaces before tokenization.
        cleaned_chars = re.sub(r"[^a-z0-9\s]", " ", normalized)
        cleaned_chars = re.sub(r"\s+", " ", cleaned_chars).strip()

        try:
            raw_tokens = word_tokenize(cleaned_chars)
        except (LookupError, PermissionError, OSError):
            raw_tokens = _FALLBACK_TOKENIZER.tokenize(cleaned_chars)

        tokens = [tok for tok in raw_tokens if tok.isalnum()]
        filtered_tokens = [tok for tok in tokens if tok not in self._stopwords]

        # Fall back to unfiltered tokens if stopword removal drops everything (e.g. "how are you").
        target_tokens = filtered_tokens if filtered_tokens else tokens

        lemmatized_tokens: list[str] = []
        for tok in target_tokens:
            try:
                lemma = self._lemmatizer.lemmatize(tok, pos="v")
                lemma = self._lemmatizer.lemmatize(lemma, pos="n")
            except (LookupError, PermissionError, OSError):
                lemma = tok
            lemmatized_tokens.append(lemma)

        return PreprocessedQuery(
            original=text,
            normalized=cleaned_chars,
            tokens=tokens,
            filtered_tokens=filtered_tokens,
            lemmatized_tokens=lemmatized_tokens,
            cleaned_text=" ".join(lemmatized_tokens),
        )

    def _build_faq_document(self, faq: dict[str, Any]) -> tuple[str, set[str]]:
        question = str(faq.get("question", ""))
        keywords = " ".join(str(k) for k in faq.get("keywords", []))
        intent = str(faq.get("intent", "")).replace("_", " ")

        q_prep = self.preprocess(question)
        k_prep = self.preprocess(f"{keywords} {intent}")

        # Weight the canonical question higher than auxiliary keywords in TF-IDF space.
        combined_text = " ".join(
            [q_prep.cleaned_text, q_prep.cleaned_text, k_prep.cleaned_text]
        ).strip()
        token_set = set(q_prep.lemmatized_tokens) | set(k_prep.lemmatized_tokens)
        return combined_text, token_set

    def reload(self) -> None:
        """Load FAQs from disk and rebuild the TF-IDF vector index."""
        with self._lock:
            if not self.faqs_path.exists():
                raise FileNotFoundError(f"FAQ file not found: {self.faqs_path}")

            with self.faqs_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, list):
                raise ValueError("faqs.json must contain a JSON array of FAQ objects")

            self.faqs = data
            corpus: list[str] = []
            token_sets: list[set[str]] = []
            for faq in self.faqs:
                doc_text, tok_set = self._build_faq_document(faq)
                corpus.append(doc_text)
                token_sets.append(tok_set)

            self._faq_token_sets = token_sets
            if corpus:
                self._vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )
                self._faq_matrix = self._vectorizer.fit_transform(corpus)
            else:
                self._vectorizer = None
                self._faq_matrix = None

    def add_faq(
        self,
        question: str,
        answer: str,
        category: str = "General",
        keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        """Append a new FAQ to faqs.json and rebuild the index."""
        question_clean = question.strip()
        answer_clean = answer.strip()
        category_clean = category.strip() or "General"
        if not question_clean or not answer_clean:
            raise ValueError("Both question and answer are required.")

        with self._lock:
            next_id = max((int(item.get("id", 0)) for item in self.faqs), default=0) + 1
            slug = re.sub(r"[^a-z0-9]+", "_", question_clean.lower()).strip("_")[:40]
            new_faq: dict[str, Any] = {
                "id": next_id,
                "category": category_clean,
                "intent": slug or f"custom_{next_id}",
                "question": question_clean,
                "keywords": [k.strip() for k in (keywords or []) if k.strip()],
                "answer": answer_clean,
            }
            updated = [*self.faqs, new_faq]
            with self.faqs_path.open("w", encoding="utf-8") as f:
                json.dump(updated, f, indent=2, ensure_ascii=False)

        self.reload()
        return new_faq

    def _check_small_talk(self, normalized_text: str) -> dict[str, Any] | None:
        text = normalized_text.strip()
        if text in GREETING_TERMS or any(
            text.startswith(g + " ") for g in ("hi", "hello", "hey")
        ):
            if len(text.split()) <= 4:
                return {
                    "matched": True,
                    "match_type": "small_talk",
                    "intent": "greeting",
                    "confidence": 1.0,
                    "cosine_similarity": 1.0,
                    "answer": (
                        "Hello! I'm the NovaTech FAQ Assistant. Ask me anything about "
                        "orders, shipping, returns, warranty, payments, or device support."
                    ),
                    "matched_question": None,
                    "category": "Assistant",
                    "suggestions": self._top_default_suggestions(),
                }
        if text in THANKS_TERMS or any(t in text for t in ("thank you", "thanks")):
            if len(text.split()) <= 6:
                return {
                    "matched": True,
                    "match_type": "small_talk",
                    "intent": "thanks",
                    "confidence": 1.0,
                    "cosine_similarity": 1.0,
                    "answer": "You're welcome! Let me know if you have any other questions.",
                    "matched_question": None,
                    "category": "Assistant",
                    "suggestions": [],
                }
        if text in GOODBYE_TERMS:
            return {
                "matched": True,
                "match_type": "small_talk",
                "intent": "goodbye",
                "confidence": 1.0,
                "cosine_similarity": 1.0,
                "answer": "Goodbye! Feel free to come back anytime you need help.",
                "matched_question": None,
                "category": "Assistant",
                "suggestions": [],
            }
        return None

    def _try_calculate(self, query_text: str) -> dict[str, Any] | None:
        """Evaluate safe arithmetic, percentage, discount, and order calculations."""
        raw = query_text.strip()
        lowered = re.sub(r"\s+", " ", raw.lower()).strip()

        def build_calc_response(
            kind: str, expression: str, formula: str, result_str: str, answer: str
        ) -> dict[str, Any]:
            return {
                "matched": True,
                "match_type": "calculation",
                "intent": f"calculate_{kind}",
                "confidence": 1.0,
                "cosine_similarity": 1.0,
                "answer": answer,
                "matched_question": None,
                "category": "Calculator",
                "suggestions": [],
                "calculation": {
                    "kind": kind,
                    "expression": expression,
                    "formula": formula,
                    "result": result_str,
                },
            }

        # 1. Shipping cost calculation using NovaTech FAQ #3 rules
        ship_match = re.match(
            r"^(?:calculate\s+|what\s+is\s+)?(?:the\s+)?shipping(?:\s+(?:cost|fee|total))?\s+(?:for|on|of)\s+\$?(\d+(?:\.\d+)?)\??$",
            lowered,
        )
        if ship_match:
            subtotal = float(ship_match.group(1))
            std_fee = 0.0 if subtotal >= 50 else 5.99
            exp_fee = 14.99
            std_total = subtotal + std_fee
            exp_total = subtotal + exp_fee
            fee_note = "Free (orders over $50)" if std_fee == 0 else "$5.99 (under $50)"
            formula = f"Subtotal ${subtotal:.2f} + Standard ${std_fee:.2f} = ${std_total:.2f}"
            answer = (
                f"For a ${subtotal:.2f} order: Standard Shipping is {fee_note}, making your total "
                f"${std_total:.2f}. Express 1–2 day shipping ($14.99) makes the total ${exp_total:.2f}."
            )
            return build_calc_response("shipping", raw, formula, f"${std_total:.2f}", answer)

        # 2. Monthly installment (EMI) calculation using NovaTech FAQ #10 rules
        emi_match = re.match(
            r"^(?:calculate\s+|what\s+is\s+)?(?:the\s+)?(?:monthly\s+)?(?:installment|installments|emi)\s+(?:for|on|of)\s+\$?(\d+(?:\.\d+)?)(?:\s+(?:over|for|in)\s+(\d+)\s+months?)?\??$",
            lowered,
        )
        if emi_match:
            amount = float(emi_match.group(1))
            months = int(emi_match.group(2)) if emi_match.group(2) else 6
            if months < 1 or months > 36:
                return build_calc_response(
                    "installment",
                    raw,
                    "Installment period must be between 1 and 36 months.",
                    "Invalid months",
                    "Please enter an installment duration between 1 and 36 months.",
                )
            if amount < 150:
                formula = f"${amount:.2f} < $150.00 minimum threshold"
                answer = (
                    f"An order of ${amount:.2f} does not qualify for interest-free monthly installments "
                    "(minimum eligible order is $150.00)."
                )
                return build_calc_response("installment", raw, formula, "Not eligible", answer)
            monthly = amount / months
            formula = f"${amount:.2f} / {months} months = ${monthly:.2f}/month"
            answer = (
                f"For a ${amount:.2f} eligible order over {months} months (0% APR), "
                f"your monthly installment is ${monthly:.2f}/month."
            )
            return build_calc_response("installment", raw, formula, f"${monthly:.2f}/mo", answer)

        # 3. Discount calculation: "15% off $120" or "20% discount on 150"
        disc_match = re.match(
            r"^(?:calculate\s+|what\s+is\s+)?(\d+(?:\.\d+)?)\s*%\s*(?:off|discount)\s*(?:on|of|from)?\s*\$?(\d+(?:\.\d+)?)\??$",
            lowered,
        )
        if disc_match:
            pct = float(disc_match.group(1))
            price = float(disc_match.group(2))
            savings = price * (pct / 100.0)
            final_price = price - savings
            formula = f"${price:.2f} - ({_format_number(pct)}% × ${price:.2f} = ${savings:.2f}) = ${final_price:.2f}"
            answer = (
                f"With {_format_number(pct)}% off ${price:.2f}, you save ${savings:.2f}, "
                f"so the final price is ${final_price:.2f}."
            )
            return build_calc_response("discount", raw, formula, f"${final_price:.2f}", answer)

        # 4. Percentage of value: "15% of 200"
        pct_of_match = re.match(
            r"^(?:calculate\s+|what\s+is\s+|find\s+)?(\d+(?:\.\d+)?)\s*%\s*(?:of|on)\s*\$?(\d+(?:\.\d+)?)\??$",
            lowered,
        )
        if pct_of_match:
            pct = float(pct_of_match.group(1))
            base = float(pct_of_match.group(2))
            res = (pct / 100.0) * base
            res_str = _format_number(res)
            formula = f"({_format_number(pct)} / 100) × {_format_number(base)} = {res_str}"
            return build_calc_response("percentage", raw, formula, res_str, f"{_format_number(pct)}% of {_format_number(base)} is {res_str}.")

        # 5. Value +/- percentage: "200 + 15%" or "200 - 15%"
        val_pct_match = re.match(
            r"^(?:calculate\s+|what\s+is\s+)?\$?(\d+(?:\.\d+)?)\s*([+-])\s*(\d+(?:\.\d+)?)\s*%\??$",
            lowered,
        )
        if val_pct_match:
            base = float(val_pct_match.group(1))
            sign = val_pct_match.group(2)
            pct = float(val_pct_match.group(3))
            delta = base * (pct / 100.0)
            res = base + delta if sign == "+" else base - delta
            res_str = _format_number(res)
            formula = f"{_format_number(base)} {sign} {_format_number(delta)} ({_format_number(pct)}%) = {res_str}"
            return build_calc_response("percentage", raw, formula, res_str, f"Result: {res_str} ({formula}).")

        # 6. General arithmetic expressions: "25 * 4 + 10", "calculate (100 - 20) / 4"
        stripped = re.sub(
            r"^(?:calculate|calc|compute|evaluate|solve|what\s+is|whats|what's|how\s+much\s+is|=)\s+",
            "",
            lowered,
        ).strip()
        stripped = stripped.rstrip("?=").strip()
        # Normalize common multiplication/division symbols and number separators.
        expr = stripped.replace("×", "*").replace("÷", "/").replace("^", "**")
        expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
        expr = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", expr)
        expr = expr.replace("$", "")

        has_operator = any(op in expr for op in ("+", "-", "*", "/", "%"))
        if has_operator and re.fullmatch(r"[0-9+\-*/%().\s]+", expr):
            try:
                value = _safe_eval_arithmetic(expr)
            except ZeroDivisionError:
                return build_calc_response(
                    "arithmetic", raw, f"{expr} -> division by zero", "Undefined", "Cannot divide by zero."
                )
            except (ValueError, SyntaxError):
                return None

            res_str = _format_number(value)
            display_expr = re.sub(r"\s+", " ", expr).strip()
            formula = f"{display_expr} = {res_str}"
            return build_calc_response("arithmetic", display_expr, formula, res_str, f"The result is {res_str}.")

        return None

    def _top_default_suggestions(self) -> list[dict[str, Any]]:
        sample_ids = {1, 6, 9, 14}
        picks = [faq for faq in self.faqs if faq.get("id") in sample_ids]
        if not picks:
            picks = self.faqs[:4]
        return [
            {
                "id": faq["id"],
                "question": faq["question"],
                "category": faq.get("category", "General"),
                "score": None,
            }
            for faq in picks
        ]

    def ask(self, user_query: str, top_k: int = 3) -> dict[str, Any]:
        """Find the best matching FAQ answer for a user question."""
        query_text = (user_query or "").strip()
        if not query_text:
            return {
                "matched": False,
                "match_type": "empty",
                "answer": "Please type a question so I can find the best matching FAQ.",
                "confidence": 0.0,
                "cosine_similarity": 0.0,
                "matched_question": None,
                "category": None,
                "suggestions": self._top_default_suggestions(),
                "nlp": {
                    "original": user_query,
                    "normalized": "",
                    "tokens": [],
                    "filtered_tokens": [],
                    "lemmatized_tokens": [],
                    "cleaned_text": "",
                },
            }

        prep = self.preprocess(query_text)
        nlp_info = {
            "original": prep.original,
            "normalized": prep.normalized,
            "tokens": prep.tokens,
            "filtered_tokens": prep.filtered_tokens,
            "lemmatized_tokens": prep.lemmatized_tokens,
            "cleaned_text": prep.cleaned_text,
        }

        small_talk = self._check_small_talk(prep.normalized)
        if small_talk is not None:
            small_talk["nlp"] = nlp_info
            return small_talk

        calculation = self._try_calculate(query_text)
        if calculation is not None:
            calculation["nlp"] = nlp_info
            return calculation

        with self._lock:
            if not self.faqs or self._vectorizer is None or self._faq_matrix is None:
                return {
                    "matched": False,
                    "match_type": "no_data",
                    "answer": "No FAQs are currently loaded.",
                    "confidence": 0.0,
                    "cosine_similarity": 0.0,
                    "matched_question": None,
                    "category": None,
                    "suggestions": [],
                    "nlp": nlp_info,
                }

            query_vec = self._vectorizer.transform([prep.cleaned_text])
            cos_scores = cosine_similarity(query_vec, self._faq_matrix).flatten()
            query_token_set = set(prep.lemmatized_tokens)
            cosine_weight = 0.82
            coverage_weight = 0.18

            ranked: list[tuple[float, float, float, set[str], int]] = []
            for idx, cos_val in enumerate(cos_scores):
                cos_score = float(cos_val)
                if query_token_set:
                    overlap_tokens = query_token_set & self._faq_token_sets[idx]
                    coverage = len(overlap_tokens) / len(query_token_set)
                else:
                    overlap_tokens = set()
                    coverage = 0.0

                # Combine TF-IDF cosine similarity with token-overlap intent signal.
                blended = (
                    (cosine_weight * cos_score) + (coverage_weight * coverage)
                    if cos_score > 0
                    else 0.0
                )
                ranked.append((blended, cos_score, coverage, overlap_tokens, idx))

            ranked.sort(key=lambda item: item[0], reverse=True)
            best_blended, best_cos, best_cov, best_overlap, best_idx = ranked[0]
            best_faq = self.faqs[best_idx]

            score_breakdown = {
                "cosine_similarity": round(best_cos, 4),
                "token_coverage": round(best_cov, 4),
                "matched_tokens": sorted(best_overlap),
                "query_tokens": prep.lemmatized_tokens,
                "cosine_weight": cosine_weight,
                "coverage_weight": coverage_weight,
                "threshold": self.similarity_threshold,
                "formula": (
                    f"({cosine_weight:.2f} × {best_cos:.4f}) + "
                    f"({coverage_weight:.2f} × {best_cov:.4f}) = {best_blended:.4f}"
                ),
                "top_candidates": [
                    {
                        "id": self.faqs[idx]["id"],
                        "question": self.faqs[idx]["question"],
                        "category": self.faqs[idx].get("category", "General"),
                        "cosine_similarity": round(cos_score, 4),
                        "token_coverage": round(cov_score, 4),
                        "blended_score": round(blended, 4),
                    }
                    for blended, cos_score, cov_score, _, idx in ranked[:top_k]
                ],
            }

            suggestions = [
                {
                    "id": self.faqs[idx]["id"],
                    "question": self.faqs[idx]["question"],
                    "category": self.faqs[idx].get("category", "General"),
                    "score": round(blended, 4),
                }
                for blended, _, _, _, idx in ranked[1 : top_k + 1]
                if blended >= 0.08
            ]

            if best_cos < self.similarity_threshold and best_blended < self.similarity_threshold:
                return {
                    "matched": False,
                    "match_type": "fallback",
                    "intent": "unknown",
                    "confidence": round(best_blended, 4),
                    "cosine_similarity": round(best_cos, 4),
                    "answer": (
                        "I couldn't find a strong FAQ match for your question. "
                        "Try rephrasing with a few specific keywords, or select one of "
                        "the suggested questions below."
                    ),
                    "matched_question": None,
                    "category": None,
                    "suggestions": suggestions or self._top_default_suggestions(),
                    "score_breakdown": score_breakdown,
                    "nlp": nlp_info,
                }

            return {
                "matched": True,
                "match_type": "faq",
                "faq_id": best_faq["id"],
                "intent": best_faq.get("intent", "faq_match"),
                "confidence": round(min(best_blended, 1.0), 4),
                "cosine_similarity": round(best_cos, 4),
                "answer": best_faq["answer"],
                "matched_question": best_faq["question"],
                "category": best_faq.get("category", "General"),
                "suggestions": suggestions,
                "score_breakdown": score_breakdown,
                "nlp": nlp_info,
            }
