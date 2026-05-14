from __future__ import annotations

import os
import re

from models.embeddings import EmbeddingModel


# ─── NLI model cache (lazy-loaded singleton) ─────────────────────────────────

_nli_model_cache: dict = {}


def _get_nli_model(model_name: str):
    """Lazy-load and cache an NLI cross-encoder model."""
    if model_name not in _nli_model_cache:
        from sentence_transformers import CrossEncoder

        _nli_model_cache[model_name] = CrossEncoder(model_name)
    return _nli_model_cache[model_name]


class HallucinationDetector:
    def __init__(
        self,
        embedder: EmbeddingModel,
        threshold: float = 0.38,
        enable_llm_judge: bool = False,
        enable_nli: bool = False,
        nli_model: str = "cross-encoder/nli-deberta-v3-xsmall",
    ):
        self.embedder = embedder
        self.threshold = threshold
        self.enable_llm_judge = enable_llm_judge
        self.enable_nli = enable_nli
        self.nli_model = nli_model

    def detect(self, answer: str, context: str) -> tuple[bool, float, dict]:
        if not answer.strip() or not context.strip():
            return True, 0.0, {"reason": "empty answer or context"}
        similarity = self.embedder.similarity(answer, context)

        # Short answers (extractive phrases) naturally have low cosine
        # similarity against long contexts.  Use a relaxed threshold
        # to avoid false positives on correct short answers.
        word_count = len(answer.split())
        effective_threshold = self.threshold if word_count > 12 else self.threshold * 0.5

        rule_flag = self._rule_based_flag(answer, context)
        llm_flag = self._llm_judge_flag(answer, context) if self.enable_llm_judge else None

        # NLI entailment check — skip for very short phrase answers
        # (NLI models expect full sentences, not 2-word phrases)
        nli_flag = None
        nli_details = None
        if self.enable_nli and word_count > 4:
            nli_flag, nli_details = self._nli_flag(answer, context)

        flagged = (
            similarity < effective_threshold
            or rule_flag
            or llm_flag is True
            or nli_flag is True
        )
        return flagged, similarity, {
            "cosine_similarity": similarity,
            "effective_threshold": effective_threshold,
            "rule_flag": rule_flag,
            "llm_flag": llm_flag,
            "nli_flag": nli_flag,
            "nli_details": nli_details,
        }

    def _nli_flag(self, answer: str, context: str) -> tuple[bool | None, str | None]:
        """Check if any answer sentence contradicts the context using NLI.

        Uses a Natural Language Inference cross-encoder that classifies
        (premise, hypothesis) pairs into: contradiction / entailment / neutral.

        If ANY answer sentence is classified as 'contradiction' against
        the context, the answer is flagged as hallucinated.  This catches
        factual errors that cosine similarity cannot detect (e.g.,
        "Paris is in Germany" has high cosine similarity with a Paris
        context, but NLI correctly labels it as contradiction).
        """
        try:
            import numpy as np

            nli = _get_nli_model(self.nli_model)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
            if not sentences:
                return False, "no_sentences"

            # Truncate context to fit NLI model's max token limit (~512)
            ctx = context[:2000]
            pairs = [(ctx, sent) for sent in sentences]
            scores = nli.predict(pairs)

            # NLI labels: typically [contradiction, entailment, neutral]
            labels = ["contradiction", "entailment", "neutral"]
            for sent, score_row in zip(sentences, scores):
                label_idx = int(np.argmax(score_row))
                confidence = float(score_row[label_idx])
                # Only flag if contradiction is HIGH confidence (>0.7)
                # to avoid false positives on ambiguous short answers
                if labels[label_idx] == "contradiction" and confidence > 0.7:
                    return True, f"contradiction ({confidence:.2f}): '{sent[:100]}...'"
            return False, "all_entailed_or_neutral"
        except Exception as exc:
            return None, f"nli_error: {exc}"

    @staticmethod
    def _rule_based_flag(answer: str, context: str) -> bool:
        if "i do not know" in answer.lower():
            return False
        answer_entities = set(re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", answer))
        context_entities = set(re.findall(r"\b[A-Z][a-zA-Z0-9]+\b", context))
        introduced = {entity for entity in answer_entities if entity not in context_entities}
        return len(introduced) >= 2

    @staticmethod
    def _llm_judge_flag(answer: str, context: str) -> bool | None:
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        try:
            from openai import OpenAI

            client = OpenAI()
            response = client.chat.completions.create(
                model=os.environ.get("TRUSTRAG_JUDGE_MODEL", "gpt-4o-mini"),
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": "Judge whether the answer is fully supported by the context. Reply only SUPPORTED or UNSUPPORTED.",
                    },
                    {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
                ],
            )
            verdict = response.choices[0].message.content.strip().upper()
            return "UNSUPPORTED" in verdict
        except Exception:
            return None
