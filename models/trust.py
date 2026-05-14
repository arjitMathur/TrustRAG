from __future__ import annotations

import re

from models.embeddings import EmbeddingModel
from models.hallucination import HallucinationDetector
from models.llm import LLMGenerator
from utils.schema import RagAnswer, RetrievedDocument


class TrustAwareResponder:
    def __init__(self, config: dict, embedder: EmbeddingModel, generator: LLMGenerator):
        trust_cfg = config["trust"]
        self.config = config
        self.mode = trust_cfg.get("response_mode", "adaptive")
        self.chat_mode = trust_cfg.get("chat_mode", "auto")
        self.alpha = trust_cfg.get("alpha", 0.55)
        self.beta = trust_cfg.get("beta", 0.45)
        self.threshold = trust_cfg.get("threshold", 0.52)
        self.llm_fallback_threshold = trust_cfg.get("llm_fallback_threshold", self.threshold)
        self.generator = generator
        self.embedder = embedder
        self.detector = HallucinationDetector(
            embedder,
            threshold=trust_cfg.get("hallucination_threshold", 0.38),
            enable_llm_judge=trust_cfg.get("enable_llm_judge", False),
            enable_nli=trust_cfg.get("enable_nli", False),
            nli_model=trust_cfg.get("nli_model", "cross-encoder/nli-deberta-v3-xsmall"),
        )
        self.query_context_threshold = trust_cfg.get("query_context_threshold", 0.5)
        # Self-correction loop config
        self.enable_self_correction = trust_cfg.get("enable_self_correction", False)
        self.max_corrections = trust_cfg.get("max_corrections", 1)

    def answer(self, question: str, retrieved_docs: list[RetrievedDocument]) -> RagAnswer:
        context = "\n\n".join(doc.text for doc in retrieved_docs)
        retrieval_similarity = max([doc.score for doc in retrieved_docs], default=0.0)

        query_context_sim = self.embedder.similarity(question, context) if context.strip() else 0.0

        if self.chat_mode == "llm_only":
            direct_answer = self.generator.generate_direct(question)
            verdict = _retrieval_verdict(query_context_sim, 0.0, self.query_context_threshold)
            return RagAnswer(
                question=question,
                answer=direct_answer,
                mode="llm_direct",
                answer_source="general_llm",
                is_grounded=False,
                confidence=0.0,
                retrieval_similarity=retrieval_similarity,
                answer_similarity=0.0,
                hallucination_flag=False,
                retrieved_docs=retrieved_docs,
                diagnostics=self._diagnostics("llm_only", query_context_sim, verdict),
                query_context_sim=query_context_sim,
                retrieval_verdict=verdict,
            )

        generative_answer = self.generator.generate(question, context)
        _, answer_similarity, _ = self.detector.detect(generative_answer, context)
        confidence = self.alpha * _clip01(retrieval_similarity) + self.beta * _clip01(answer_similarity)

        if self.chat_mode == "auto" and confidence < self.llm_fallback_threshold:
            direct_answer = self.generator.generate_direct(question)
            verdict = _retrieval_verdict(query_context_sim, answer_similarity, self.query_context_threshold)
            return RagAnswer(
                question=question,
                answer=direct_answer,
                mode="llm_direct",
                answer_source="general_llm",
                is_grounded=False,
                confidence=confidence,
                retrieval_similarity=retrieval_similarity,
                answer_similarity=answer_similarity,
                hallucination_flag=False,
                retrieved_docs=retrieved_docs,
                diagnostics=self._diagnostics("auto_llm_fallback", query_context_sim, verdict),
                query_context_sim=query_context_sim,
                retrieval_verdict=verdict,
            )

        if self.mode == "generative":
            final_mode = "generative"
            answer = generative_answer
        elif self.mode == "extractive":
            final_mode = "extractive"
            answer = extract_answer(question, retrieved_docs)
        else:
            final_mode = "generative" if confidence > self.threshold else "extractive"
            answer = generative_answer if final_mode == "generative" else extract_answer(question, retrieved_docs)

        hallucination_flag, final_answer_similarity, hal_details = self.detector.detect(answer, context)

        # ─── Self-Correction Loop ────────────────────────────────────────
        # If hallucination is detected AND self-correction is enabled AND
        # the answer was generative, ask the LLM to revise its answer
        # using only the context.  This creates a closed feedback loop:
        # detect → diagnose → repair.
        correction_attempts = 0
        while (
            hallucination_flag
            and self.enable_self_correction
            and correction_attempts < self.max_corrections
            and final_mode == "generative"
        ):
            issue = hal_details.get("nli_details") or hal_details.get("cosine_similarity", "low faithfulness")
            corrected = self.generator.generate_correction(
                question, context, answer, str(issue)
            )
            if corrected and corrected.strip() and corrected.strip() != answer.strip():
                answer = corrected
                hallucination_flag, final_answer_similarity, hal_details = self.detector.detect(answer, context)
                correction_attempts += 1
            else:
                break
        # ─── End Self-Correction Loop ────────────────────────────────────

        final_confidence = self.alpha * _clip01(retrieval_similarity) + self.beta * _clip01(final_answer_similarity)
        verdict = _retrieval_verdict(query_context_sim, final_answer_similarity, self.query_context_threshold)

        diag = self._diagnostics("rag", query_context_sim, verdict)
        if correction_attempts > 0:
            diag["self_correction_attempts"] = correction_attempts

        return RagAnswer(
            question=question,
            answer=answer,
            mode=final_mode,
            answer_source="rag",
            is_grounded=True,
            confidence=final_confidence,
            retrieval_similarity=retrieval_similarity,
            answer_similarity=final_answer_similarity,
            hallucination_flag=hallucination_flag,
            retrieved_docs=retrieved_docs,
            diagnostics=diag,
            query_context_sim=query_context_sim,
            retrieval_verdict=verdict,
        )

    def _diagnostics(self, route: str, query_context_sim: float = 0.0, verdict: str = "unchecked") -> dict:
        return {
            "route": route,
            "chat_mode": self.chat_mode,
            "response_mode": self.mode,
            "query_context_sim": query_context_sim,
            "retrieval_verdict": verdict,
            **self.embedder.diagnostics(),
            **self.generator.diagnostics(),
        }


def _retrieval_verdict(query_context_sim: float, answer_sim: float, qc_threshold: float) -> str:
    """3-way verdict for viva / UI display."""
    if query_context_sim < qc_threshold:
        return "low_context_relevance"
    if answer_sim < 0.5:
        return "possible_hallucination"
    return "valid"


def extract_answer(question: str, retrieved_docs: list[RetrievedDocument]) -> str:
    if not retrieved_docs:
        return "No supporting evidence was retrieved."
    _stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "about", "between",
        "through", "after", "before", "above", "below", "and", "but", "or",
        "not", "no", "so", "if", "than", "too", "very", "just", "that",
        "this", "it", "its", "what", "which", "who", "whom", "how", "when",
        "where", "why", "all", "each", "both", "more", "most", "other",
        "some", "such", "only", "own", "same", "then", "there", "these",
        "those", "up", "out", "over",
    }
    question_terms = set(re.findall(r"[a-zA-Z0-9]+", question.lower())) - _stopwords
    sentences = []
    for doc in retrieved_docs:
        for sentence in re.split(r"(?<=[.!?])\s+", doc.text):
            if sentence.strip():
                sent_terms = set(re.findall(r"[a-zA-Z0-9]+", sentence.lower())) - _stopwords
                overlap = len(question_terms & sent_terms)
                sentences.append((overlap, doc.score, sentence.strip()))
    sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return sentences[0][2] if sentences else retrieved_docs[0].text[:350]


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
