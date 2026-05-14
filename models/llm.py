from __future__ import annotations

import os
import re
import json
import urllib.error
import urllib.request


class LLMGenerator:
    def __init__(self, config: dict, eval_mode: bool = False):
        self.config = config
        self.provider = config["generation"].get("provider", "local")
        self.eval_mode = eval_mode  # True = short extractive answers (benchmarks), False = detailed answers (web UI)
        self.pipeline = None
        self.last_diagnostics = {
            "llm_provider_requested": self.provider,
            "llm_provider_actual": None,
            "llm_model": self._model_name(),
            "llm_fallback_used": None,
            "llm_error": None,
        }
        if self.provider == "local":
            self._init_local()

    def diagnostics(self) -> dict:
        return dict(self.last_diagnostics)

    def _init_local(self) -> None:
        if os.environ.get("TRUSTRAG_ALLOW_MODEL_DOWNLOAD", "0") != "1":
            return
        try:
            from transformers import pipeline

            model_name = self.config["generation"].get("local_model_name", "google/flan-t5-small")
            self.pipeline = pipeline("text2text-generation", model=model_name)
        except Exception:
            self.pipeline = None

    def generate(self, question: str, context: str) -> str:
        if self.provider == "ollama":
            return self._generate_ollama(question, context)
        if self.provider == "openai":
            return self._generate_openai(question, context)
        if self.pipeline is not None:
            prompt = self._build_prompt(question, context)
            result = self.pipeline(
                prompt,
                max_new_tokens=self.config["generation"].get("max_new_tokens", 180),
                do_sample=False,
            )
            return result[0]["generated_text"].strip()
        self._set_llm_diagnostics("extractive_fallback", "extractive_sentence", True, "local HF pipeline unavailable")
        return self._extractive_sentence_answer(question, context)

    def generate_direct(self, question: str) -> str:
        if self.provider == "ollama":
            return self._generate_ollama_direct(question)
        if self.provider == "openai":
            return self._generate_openai_direct(question)
        if self.pipeline is not None:
            result = self.pipeline(
                self._direct_prompt(question),
                max_new_tokens=self.config["generation"].get("max_new_tokens", 180),
                do_sample=False,
            )
            return result[0]["generated_text"].strip()
        self._set_llm_diagnostics("none", "extractive_sentence", True, "local HF pipeline unavailable")
        return "I do not have enough retrieved evidence to answer this confidently."

    def generate_with_raw_prompt(self, prompt: str) -> str:
        """Send an arbitrary prompt to the configured LLM provider.

        Used by HyDE (hypothetical document generation) and other modules
        that need raw prompt access without the standard QA template.
        """
        if self.provider == "ollama":
            return self._generate_ollama_raw(prompt)
        if self.provider == "openai":
            return self._generate_openai_raw(prompt)
        if self.pipeline is not None:
            result = self.pipeline(
                prompt,
                max_new_tokens=self.config["generation"].get("max_new_tokens", 180),
                do_sample=False,
            )
            return result[0]["generated_text"].strip()
        return ""

    def generate_correction(self, question: str, context: str,
                            previous_answer: str, issue: str) -> str:
        """Ask the LLM to correct a hallucinated answer.

        Used by the self-correction loop in the trust layer.  Prompts the
        LLM to rewrite its answer using ONLY the provided context, informed
        by a description of what was wrong with the previous attempt.
        """
        if self.eval_mode:
            prompt = (
                f"Your previous answer was flagged as unfaithful. "
                f"Issue: {issue}\n\n"
                f"Context:\n{context}\n\n"
                f"Q: {question}\n"
                f"Previous answer (flagged): {previous_answer}\n\n"
                f"Give the shortest correct answer using ONLY the context above. "
                f"Just a few words. If the context doesn't contain the answer, say 'unknown'.\n"
                f"Corrected answer:"
            )
        else:
            prompt = (
                f"You previously answered a question but your answer was "
                f"flagged as unfaithful to the provided context. "
                f"The issue: {issue}\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}\n"
                f"Your previous (flagged) answer: {previous_answer}\n\n"
                f"Rewrite your answer using ONLY information from the context above. "
                f"If the context does not contain the answer, say "
                f"'I do not know based on the provided context.'\n"
                f"Corrected answer:"
            )
        return self.generate_with_raw_prompt(prompt)

    def _generate_ollama(self, question: str, context: str) -> str:
        generation_cfg = self.config["generation"]
        host = generation_cfg.get("ollama_host", "http://127.0.0.1:11434").rstrip("/")
        model = generation_cfg.get("ollama_model", "llama3.2")
        timeout = generation_cfg.get("request_timeout_sec", 120)
        payload = {
            "model": model,
            "prompt": self._build_prompt(question, context),
            "stream": False,
            "options": {
                "temperature": generation_cfg.get("temperature", 0.1),
                "num_predict": generation_cfg.get("max_new_tokens", 180),
            },
        }
        request = urllib.request.Request(
            f"{host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = result.get("response", "").strip()
            if answer:
                self._set_llm_diagnostics("ollama", model, False, None)
                return answer
            self._set_llm_diagnostics("extractive_fallback", "extractive_sentence", True, "Ollama returned an empty response")
            return self._extractive_sentence_answer(question, context)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            self._set_llm_diagnostics("extractive_fallback", "extractive_sentence", True, str(exc))
            return self._extractive_sentence_answer(question, context)

    def _generate_ollama_direct(self, question: str) -> str:
        generation_cfg = self.config["generation"]
        host = generation_cfg.get("ollama_host", "http://127.0.0.1:11434").rstrip("/")
        model = generation_cfg.get("ollama_model", "llama3.2")
        timeout = generation_cfg.get("request_timeout_sec", 120)
        payload = {
            "model": model,
            "prompt": self._direct_prompt(question),
            "stream": False,
            "options": {
                "temperature": generation_cfg.get("temperature", 0.1),
                "num_predict": generation_cfg.get("max_new_tokens", 180),
            },
        }
        request = urllib.request.Request(
            f"{host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = result.get("response", "").strip()
            self._set_llm_diagnostics("ollama", model, not bool(answer), None if answer else "Ollama returned an empty response")
            return answer or "I could not generate an answer."
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            self._set_llm_diagnostics("none", model, True, str(exc))
            return "The selected LLM provider did not respond."

    def _generate_openai(self, question: str, context: str) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            response = client.chat.completions.create(
                model=self.config["generation"].get("openai_model", "gpt-4o-mini"),
                temperature=self.config["generation"].get("temperature", 0.1),
                messages=[
                    {"role": "system", "content": "Answer only using the provided context. If unsupported, say you do not know."},
                    {"role": "user", "content": self._prompt(question, context)},
                ],
            )
            self._set_llm_diagnostics("openai", self.config["generation"].get("openai_model", "gpt-4o-mini"), False, None)
            return response.choices[0].message.content.strip()
        except Exception as exc:
            self._set_llm_diagnostics("extractive_fallback", "extractive_sentence", True, str(exc))
            return self._extractive_sentence_answer(question, context)

    def _generate_openai_direct(self, question: str) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            response = client.chat.completions.create(
                model=self.config["generation"].get("openai_model", "gpt-4o-mini"),
                temperature=self.config["generation"].get("temperature", 0.1),
                messages=[
                    {"role": "system", "content": "Answer the user's question clearly and honestly."},
                    {"role": "user", "content": question},
                ],
            )
            self._set_llm_diagnostics("openai", self.config["generation"].get("openai_model", "gpt-4o-mini"), False, None)
            return response.choices[0].message.content.strip()
        except Exception as exc:
            self._set_llm_diagnostics("none", self.config["generation"].get("openai_model", "gpt-4o-mini"), True, str(exc))
            return "The selected LLM provider did not respond."

    def _generate_ollama_raw(self, prompt: str) -> str:
        """Send a raw prompt to Ollama without any template wrapping."""
        generation_cfg = self.config["generation"]
        host = generation_cfg.get("ollama_host", "http://127.0.0.1:11434").rstrip("/")
        model = generation_cfg.get("ollama_model", "llama3.2")
        timeout = generation_cfg.get("request_timeout_sec", 120)
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": generation_cfg.get("temperature", 0.1),
                "num_predict": generation_cfg.get("max_new_tokens", 180),
            },
        }
        request = urllib.request.Request(
            f"{host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "").strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return ""

    def _generate_openai_raw(self, prompt: str) -> str:
        """Send a raw prompt to OpenAI without any template wrapping."""
        try:
            from openai import OpenAI

            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            response = client.chat.completions.create(
                model=self.config["generation"].get("openai_model", "gpt-4o-mini"),
                temperature=self.config["generation"].get("temperature", 0.1),
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""

    def _set_llm_diagnostics(self, actual: str, model: str, fallback_used: bool, error: str | None) -> None:
        self.last_diagnostics = {
            "llm_provider_requested": self.provider,
            "llm_provider_actual": actual,
            "llm_model": model,
            "llm_fallback_used": fallback_used,
            "llm_error": error,
        }

    def _model_name(self) -> str:
        generation_cfg = self.config["generation"]
        if self.provider == "ollama":
            return generation_cfg.get("ollama_model", "llama3.2")
        if self.provider == "openai":
            return generation_cfg.get("openai_model", "gpt-4o-mini")
        return generation_cfg.get("local_model_name", "google/flan-t5-small")


    def _build_prompt(self, question: str, context: str) -> str:
        """Select the right prompt style based on eval_mode."""
        if self.eval_mode:
            return self._prompt_eval(question, context)
        return self._prompt_interactive(question, context)

    @staticmethod
    def _prompt_eval(question: str, context: str) -> str:
        """Benchmark prompt: produces short, extractive answers for SQuAD-style evaluation."""
        return (
            "You are a precise question-answering assistant. "
            "Answer the question using ONLY the provided context.\n"
            "IMPORTANT: Give the shortest possible answer. Use exact words or phrases from the context. "
            "Do NOT write full sentences or explanations. Just the answer.\n\n"
            "Examples:\n"
            "Q: Who won the game? A: Denver Broncos\n"
            "Q: What color was it? A: gold\n"
            "Q: How many times? A: 8\n\n"
            f"Context:\n{context}\n\n"
            f"Q: {question}\nA:"
        )

    @staticmethod
    def _prompt_interactive(question: str, context: str) -> str:
        """Interface prompt: produces clear, detailed answers for the web UI."""
        return (
            "You are an expert AI assistant. Answer the user's question using ONLY the provided context.\n"
            "Think carefully about what the question is asking. Ignore irrelevant details in the context.\n"
            "Write a clear, complete, and detailed sentence.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Expert Answer:"
        )

    @staticmethod
    def _direct_prompt(question: str) -> str:
        return (
            "You are a knowledgeable AI assistant. Answer the following question "
            "in a clear, complete sentence. If you are uncertain, say so.\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    @staticmethod
    def _extractive_sentence_answer(question: str, context: str) -> str:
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
        sentences = re.split(r"(?<=[.!?])\s+", context.strip())
        question_terms = set(re.findall(r"[a-zA-Z0-9]+", question.lower())) - _stopwords
        best = max(
            sentences,
            key=lambda sentence: len(question_terms & (set(re.findall(r"[a-zA-Z0-9]+", sentence.lower())) - _stopwords)),
            default=context[:300],
        )
        return best.strip()
