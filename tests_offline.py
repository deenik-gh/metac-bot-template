"""Offline checks for DeenikBot (no API calls). Run: uv run python tests_offline.py"""
import asyncio
from unittest.mock import patch

from deenik_bot import DeenikBot, build_llms, extremized_log_odds_mean, FORECASTER_MODELS


def test_extremize():
    assert abs(extremized_log_odds_mean([0.5, 0.5]) - 0.5) < 1e-9
    p = extremized_log_odds_mean([0.7, 0.7, 0.7])
    assert 0.7 < p < 0.8, p
    assert extremized_log_odds_mean([0.999] * 3) == 0.98
    assert extremized_log_odds_mean([0.001] * 3) == 0.02
    print("extremize ok:", round(p, 3))


from forecasting_tools import GeneralLlm


class FakeLlm(GeneralLlm):
    def __init__(self, text):
        super().__init__(model="openrouter/fake/fake")
        self.text = text

    async def invoke(self, prompt):
        return self.text


class FakeQuestion:
    question_text = "Will X happen before 2027?"
    resolution_criteria = "Resolves yes if X happens."
    fine_print = ""
    page_url = "https://example.com/q"


async def test_research_and_ensemble():
    bot = DeenikBot(llms=build_llms(), publish_reports_to_metaculus=False)
    bot._llms["query_writer"] = FakeLlm("query one\nquery two\nquery three")
    bot._llms["research_writer"] = FakeLlm("BRIEF")

    async def fake_invoke(self, q):
        return f"1. Title for {q}\n   https://site/{q[:5]}\n   snippet\n\n2. Dup\n   https://site/shared\n   s"

    with patch("deenik_bot.KeenableSearcher.invoke", fake_invoke):
        research = await bot.run_research(FakeQuestion())
    assert research.startswith("BRIEF"), research[:50]
    assert research.count("https://site/shared") == 1, "dedupe failed"
    print("research ok")

    seen = []
    # ensemble: check purpose remapping inside tasks
    from deenik_bot import _forecaster_slot

    async def one():
        _forecaster_slot.set(next(bot._slot_counter))
        await asyncio.sleep(0)
        seen.append(bot.get_llm("default", "llm").model)

    await asyncio.gather(*(one() for _ in range(6)))
    assert set(seen) == set(FORECASTER_MODELS), seen
    assert bot.get_llm("default", "llm").model == FORECASTER_MODELS[0]
    print("ensemble ok:", sorted(set(seen)))


if __name__ == "__main__":
    test_extremize()
    asyncio.run(test_research_and_ensemble())
    print("ALL OFFLINE CHECKS PASSED")
