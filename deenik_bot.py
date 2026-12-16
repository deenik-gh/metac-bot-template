"""
DeenikBot: upgrades on top of Metaculus's FallTemplateBot2026.

What it adds:
1. Multi-query research. A cheap model writes several search queries for each
   question, Keenable runs all of them, results are de-duplicated, and a strong
   model condenses them into a research brief (current status, base rates,
   scheduled events before the deadline).
2. A two-model ensemble. Each question gets several forecasts; they alternate
   between two different frontier models so their errors don't all lean the
   same way.
3. Calibration for yes/no questions. Instead of a plain median, forecasts are
   averaged in log-odds space and pushed slightly away from 50% (extremized),
   which is the standard fix for ensembles of models that hedge.

Model names and settings live in the constants below so they are easy to tune.
"""

from __future__ import annotations

import asyncio
import contextvars
import itertools
import logging
import math
from datetime import datetime

from forecasting_tools import (
    BinaryQuestion,
    GeneralLlm,
    MetaculusQuestion,
    PredictionTypes,
    clean_indents,
)

from integrations.keenable_searcher import KeenableSearcher
from main import FallTemplateBot2026

logger = logging.getLogger(__name__)

# ----------------------------- tunable settings -----------------------------
FORECASTER_MODELS = [
    "openrouter/anthropic/claude-sonnet-5.5",
    "openrouter/openai/gpt-6.2-sol",
]
CHEAP_MODEL = "openrouter/anthropic/claude-haiku-5.5"
RESEARCH_WRITER_MODEL = "openrouter/anthropic/claude-sonnet-5.5"

NUM_SEARCH_QUERIES = 3          # extra queries written per question
RESULTS_PER_QUERY = 8           # Keenable results per query
MAX_RESEARCH_CHARS = 24000      # cap on raw search text sent to the writer
EXTREMIZE_FACTOR = 1.25         # 1.0 = plain log-odds mean; >1 pushes away from 50%
PROB_FLOOR, PROB_CEIL = 0.02, 0.98
# ----------------------------------------------------------------------------

_forecaster_slot: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "forecaster_slot", default=None
)


def extremized_log_odds_mean(
    probs: list[float], factor: float = EXTREMIZE_FACTOR
) -> float:
    """Average probabilities in log-odds space, then scale away from 50%."""
    if not probs:
        raise ValueError("No probabilities to aggregate")
    clipped = [min(max(p, 1e-4), 1 - 1e-4) for p in probs]
    mean_logit = sum(math.log(p / (1 - p)) for p in clipped) / len(clipped)
    p = 1 / (1 + math.exp(-factor * mean_logit))
    return min(max(p, PROB_FLOOR), PROB_CEIL)


def build_llms() -> dict[str, GeneralLlm | str]:
    llms: dict[str, GeneralLlm | str] = {
        "default": GeneralLlm(
            model=FORECASTER_MODELS[0], temperature=0.3, timeout=120, allowed_tries=2
        ),
        "summarizer": GeneralLlm(model=CHEAP_MODEL, temperature=0.3),
        "parser": GeneralLlm(model=CHEAP_MODEL, temperature=0.0),
        "researcher": "deenik-multi-search",
        "query_writer": GeneralLlm(model=CHEAP_MODEL, temperature=0.5),
        "research_writer": GeneralLlm(
            model=RESEARCH_WRITER_MODEL, temperature=0.2, timeout=120, allowed_tries=2
        ),
    }
    for i, model in enumerate(FORECASTER_MODELS):
        llms[f"forecaster_{i}"] = GeneralLlm(
            model=model, temperature=0.3, timeout=120, allowed_tries=2
        )
    return llms


class DeenikBot(FallTemplateBot2026):
    """Template bot plus multi-query research, a model ensemble and calibration."""

    _slot_counter = itertools.count()

    # ------------------------------ ensemble -------------------------------
    def get_llm(self, purpose="default", guarantee_type=None):  # type: ignore[override]
        slot = _forecaster_slot.get()
        if purpose == "default" and slot is not None:
            purpose = f"forecaster_{slot % len(FORECASTER_MODELS)}"
        return super().get_llm(purpose, guarantee_type)

    async def _make_prediction(self, question: MetaculusQuestion, research: str):
        _forecaster_slot.set(next(self._slot_counter))
        return await super()._make_prediction(question, research)

    # ------------------------------ research -------------------------------
    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            queries = await self._write_search_queries(question)
            searcher = KeenableSearcher(max_results=RESULTS_PER_QUERY)
            results = await asyncio.gather(
                *(searcher.invoke(q) for q in queries), return_exceptions=True
            )
            raw_sections = []
            seen_urls: set[str] = set()
            for query, result in zip(queries, results):
                if isinstance(result, Exception):
                    logger.warning(f"Search failed for '{query}': {result}")
                    continue
                kept = []
                for block in result.split("\n\n"):
                    lines = block.strip().splitlines()
                    url = lines[1].strip() if len(lines) > 1 else ""
                    if url and url in seen_urls:
                        continue
                    seen_urls.add(url)
                    kept.append(block)
                if kept:
                    raw_sections.append(f"## Search: {query}\n" + "\n\n".join(kept))
            raw = "\n\n".join(raw_sections)[:MAX_RESEARCH_CHARS]
            if not raw:
                logger.warning(f"No search results for {question.page_url}")
                return "No search results were found."

            brief = await self._write_research_brief(question, raw)
            research = f"{brief}\n\n---\nRaw search results:\n{raw}"
            logger.info(f"Research for {question.page_url}:\n{brief}")
            return research

    async def _write_search_queries(self, question: MetaculusQuestion) -> list[str]:
        base = [question.question_text]
        prompt = clean_indents(
            f"""
            Write {NUM_SEARCH_QUERIES} short web search queries (each under 12 words)
            that would best help forecast this question. Cover: (1) the latest news
            on the exact subject, (2) any scheduled events or deadlines before the
            question closes, (3) the historical base rate for events like this.
            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Question: {question.question_text}
            Resolution criteria: {question.resolution_criteria}

            Return only the queries, one per line, with no numbering.
            """
        )
        try:
            text = await self.get_llm("query_writer", "llm").invoke(prompt)
            extra = [
                line.strip(" -*•0123456789.\t")
                for line in text.splitlines()
                if line.strip()
            ]
            return base + [q for q in extra if q][:NUM_SEARCH_QUERIES]
        except Exception as e:  # research should degrade, not fail
            logger.warning(f"Query writing failed, using question text only: {e}")
            return base

    async def _write_research_brief(self, question: MetaculusQuestion, raw: str) -> str:
        prompt = clean_indents(
            f"""
            You are the research assistant to a superforecaster. Using ONLY the
            search results below, write a concise brief (under 400 words) with:
            1. Current status: has anything already happened that settles or nearly
               settles the question? Quote dates.
            2. Key scheduled events or deadlines before the question closes.
            3. Base rate: how often do events like this happen in comparable cases?
            4. The strongest evidence for Yes and for No.
            Note when sources conflict or look outdated. Do not give a forecast.
            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Question: {question.question_text}
            Resolution criteria: {question.resolution_criteria}
            {question.fine_print}

            Search results:
            {raw}
            """
        )
        try:
            return await self.get_llm("research_writer", "llm").invoke(prompt)
        except Exception as e:
            logger.warning(f"Research brief failed, passing raw results: {e}")
            return "(Research brief unavailable; see raw results.)"

    # ----------------------------- calibration -----------------------------
    async def _aggregate_predictions(
        self, predictions: list[PredictionTypes], question: MetaculusQuestion
    ) -> PredictionTypes:
        if isinstance(question, BinaryQuestion) and all(
            isinstance(p, (int, float)) for p in predictions
        ):
            agg = extremized_log_odds_mean([float(p) for p in predictions])
            logger.info(
                f"Aggregated {question.page_url}: {predictions} -> {agg:.3f}"
            )
            return agg  # type: ignore[return-value]
        return await super()._aggregate_predictions(predictions, question)
