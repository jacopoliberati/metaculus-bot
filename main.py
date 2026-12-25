import argparse
import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)
from integrations.keenable_searcher import KeenableSearcher

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configurazione a costo zero (Gemini livello gratuito + AskNews).
# I nomi dei modelli si possono cambiare dai "Variables" di GitHub senza toccare il codice.
# ---------------------------------------------------------------------------
import os

GEMINI_MAIN_MODEL = os.getenv("GEMINI_MAIN_MODEL") or "gemini/gemini-3.8-flash"
GEMINI_LITE_MODEL = os.getenv("GEMINI_LITE_MODEL") or "gemini/gemini-3.5-flash-lite"
# Ripiego gratuito quando la quota giornaliera di Gemini e' finita (solo se c'e' la chiave Groq).
GROQ_BACKUP = (os.getenv("GROQ_BACKUP_MODEL") or "groq/openai/gpt-oss-120b") if os.getenv("GROQ_API_KEY") else None


import html as _html
import re as _re
import xml.etree.ElementTree as _ET

import requests as _requests


# Data "di oggi" per il bot. In produzione e' None (= adesso); nel backtest viene impostata
# alla data di apertura della domanda, cosi' prompt e notizie vedono solo il passato.
NEWS_CUTOFF = None

# Calibrazione delle probabilita' binarie: p' = sigmoid(a * logit(p) + b).
# Valori di default = identita'; si cambiano dalle "Variables" di GitHub (CALIB_A, CALIB_B).
CALIB_A = float(os.getenv("CALIB_A") or 1.0)
CALIB_B = float(os.getenv("CALIB_B") or 0.0)


def _now() -> datetime:
    return NEWS_CUTOFF or datetime.now(timezone.utc)


def _today_str() -> str:
    return _now().strftime("%Y-%m-%d")


NUMERIC_SPREAD = float(os.getenv("NUMERIC_SPREAD") or 1.15)


def _widen_percentiles(percentile_list, question):
    """Allarga i percentili attorno alla mediana di NUMERIC_SPREAD (solo domande numeriche, non date)."""
    try:
        if NUMERIC_SPREAD == 1.0 or isinstance(question, DateQuestion) or len(percentile_list) < 2:
            return percentile_list
        pts = sorted(percentile_list, key=lambda p: p.percentile)
        xs = [p.percentile for p in pts]
        vs = [float(p.value) for p in pts]
        med = vs[0]
        for k in range(len(xs) - 1):
            if xs[k] <= 0.5 <= xs[k + 1]:
                t = (0.5 - xs[k]) / (xs[k + 1] - xs[k]) if xs[k + 1] != xs[k] else 0.0
                med = vs[k] + t * (vs[k + 1] - vs[k])
                break
        lo = None if question.open_lower_bound else question.lower_bound
        hi = None if question.open_upper_bound else question.upper_bound
        out = []
        prev = None
        for p, v in zip(pts, vs):
            nv = med + NUMERIC_SPREAD * (v - med)
            if lo is not None:
                nv = max(nv, lo)
            if hi is not None:
                nv = min(nv, hi)
            if prev is not None and nv <= prev:
                nv = prev + abs(prev) * 1e-6 + 1e-9
            prev = nv
            out.append(Percentile(percentile=p.percentile, value=nv))
        logger.info("Percentili allargati x%.2f attorno alla mediana %.4g", NUMERIC_SPREAD, med)
        return out
    except Exception as e:
        logger.warning("Allargamento percentili saltato: %s", str(e)[:150])
        return percentile_list


def _calibrate(p: float) -> float:
    import math
    p = max(0.01, min(0.99, p))
    z = CALIB_A * math.log(p / (1 - p)) + CALIB_B
    return 1 / (1 + math.exp(-z))


def _google_news_rss(query: str, max_items: int = 8) -> list:
    """Ricerca notizie gratuita (senza chiave) tramite il feed RSS di Google News."""
    from datetime import timedelta
    from email.utils import parsedate_to_datetime
    if NEWS_CUTOFF is None:
        q = query + " when:30d"
    else:
        q = query + " after:" + (NEWS_CUTOFF - timedelta(days=30)).strftime("%Y-%m-%d") \
            + " before:" + NEWS_CUTOFF.strftime("%Y-%m-%d")
    params = {"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    import time as _time
    for attempt in range(4):
        r = _requests.get("https://news.google.com/rss/search", params=params, timeout=20,
                          headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 429 or attempt == 3:
            break
        _time.sleep(10 * (attempt + 1))  # Google limita le richieste ravvicinate: attendo e riprovo
    r.raise_for_status()
    root = _ET.fromstring(r.content)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        raw_date = item.findtext("pubDate") or ""
        if NEWS_CUTOFF is not None:
            try:
                if parsedate_to_datetime(raw_date) >= NEWS_CUTOFF:
                    continue  # notizia successiva al momento simulato: scartata
            except Exception:
                continue
        date = raw_date[:16]
        desc = _re.sub("<[^>]+>", " ", _html.unescape(item.findtext("description") or ""))
        out.append("- " + date + " | " + title + " | " + " ".join(desc.split())[:300])
        if len(out) >= max_items:
            break
    return out


import time as _time


class RateLimitedLlm(GeneralLlm):
    """GeneralLlm con un tetto di richieste al minuto per modello (livello gratuito di Gemini)
    e attesa automatica quando arriva un 429 "al minuto". Sui limiti giornalieri non ritenta."""

    _calls: dict = {}
    _locks: dict = {}

    def __init__(self, model: str, rpm: int = 12, **kwargs):
        super().__init__(model=model, **kwargs)
        self._rpm = rpm

    async def _wait_slot(self) -> None:
        key = (id(asyncio.get_running_loop()), self.model)
        lock = RateLimitedLlm._locks.setdefault(key, asyncio.Lock())
        async with lock:
            while True:
                now = _time.monotonic()
                calls = [t for t in RateLimitedLlm._calls.get(key, []) if now - t < 60]
                if len(calls) < self._rpm:
                    calls.append(now)
                    RateLimitedLlm._calls[key] = calls
                    return
                await asyncio.sleep(60 - (now - calls[0]) + 0.5)

    async def invoke(self, prompt, system_prompt=None) -> str:
        for attempt in range(4):
            await self._wait_slot()
            try:
                return await super().invoke(prompt, system_prompt=system_prompt)
            except Exception as e:
                msg = str(e)
                per_minute = ("429" in msg or "RateLimit" in msg) and "PerDay" not in msg
                overloaded = "503" in msg or "ServiceUnavailable" in msg or "overloaded" in msg.lower()
                if not (per_minute or overloaded) or attempt == 3:
                    raise
                wait = 60 if per_minute else 20
                logger.warning("%s su %s: attendo %d s e riprovo",
                               "Limite al minuto" if per_minute else "Modello sovraccarico", self.model, wait)
                await asyncio.sleep(wait)
        raise RuntimeError("non raggiungibile")


class FallbackLlm(RateLimitedLlm):
    """Prova il modello principale; se fallisce (per esempio quota giornaliera gratuita esaurita)
    ripiega sul modello leggero, che ha una quota giornaliera molto piu' ampia."""

    def __init__(self, primary: str, backup: str, rpm_primary: int = 4, rpm_backup: int = 12,
                 last_resort: str = None, **kwargs):
        super().__init__(primary, rpm=rpm_primary, **kwargs)
        self._backup_llm = RateLimitedLlm(backup, rpm=rpm_backup, **kwargs)
        # Ultima risorsa (Groq gratuito) se anche il modello leggero ha finito la quota giornaliera.
        self._last_llm = RateLimitedLlm(last_resort, rpm=20, **kwargs) if last_resort else None

    async def invoke(self, prompt, system_prompt=None) -> str:
        try:
            return await super().invoke(prompt, system_prompt=system_prompt)
        except Exception as e:
            logger.warning("Modello principale non disponibile (%s): uso %s", type(e).__name__, self._backup_llm.model)
            try:
                return await self._backup_llm.invoke(prompt, system_prompt=system_prompt)
            except Exception as e2:
                if self._last_llm is None:
                    raise
                logger.warning("Anche %s non disponibile (%s): uso %s", self._backup_llm.model,
                               type(e2).__name__, self._last_llm.model)
                return await self._last_llm.invoke(prompt, system_prompt=system_prompt)


_PROB_RE = _re.compile(r"Probability:\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%", _re.I)


class ParserLlm(FallbackLlm):
    """Per le domande si/no legge "Probability: ZZ%" direttamente dal testo, senza chiamare
    nessun modello (risparmia quota). Negli altri casi usa i modelli come prima."""

    async def invoke(self, prompt, system_prompt=None) -> str:
        text = str(prompt)
        if "BinaryPrediction" in text and "START TEXT" in text:
            body = text.split("START TEXT", 1)[1].split("END TEXT", 1)[0]
            found = _PROB_RE.findall(body)
            if found:
                p = max(0.1, min(99.9, float(found[-1]))) / 100
                return '{"prediction_in_decimal": %.4f}' % p
        return await super().invoke(prompt, system_prompt=system_prompt)


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ############################ AGGIORNAMENTO PREVISIONI ##############################
    # Conta l'ultima previsione prima della chiusura: oltre alle domande nuove, il bot
    # aggiorna quelle gia' previste quando la previsione e' "vecchia" rispetto al tempo
    # che manca alla chiusura. (ore alla chiusura almeno, eta' minima in ore)
    UPDATE_SCHEDULE = [(168, 96), (72, 48), (24, 24), (6, 12), (2, 4), (0, 2)]
    MAX_UPDATES_PER_RUN = int(os.getenv("MAX_UPDATES_PER_RUN") or 8)

    @staticmethod
    def _aware(d):
        if d is None:
            return None
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)

    def _needs_update(self, q, now) -> bool:
        try:
            last = self._aware(q.timestamp_of_my_last_forecast)
        except Exception:
            last = None
        close = self._aware(q.close_time)
        if last is None or close is None:
            return False
        hours_left = (close - now).total_seconds() / 3600
        if hours_left <= 0:
            return False
        age = (now - last).total_seconds() / 3600
        for min_left, min_age in self.UPDATE_SCHEDULE:
            if hours_left >= min_left:
                return age >= min_age
        return False

    async def forecast_questions(self, questions, return_exceptions=False):
        if not self.skip_previously_forecasted_questions or (os.getenv("UPDATE_ENABLED") or "1") != "1":
            return await super().forecast_questions(questions, return_exceptions)
        now = datetime.now(timezone.utc)
        new = [q for q in questions if not q.already_forecasted]
        stale = [q for q in questions if q.already_forecasted and self._needs_update(q, now)]
        stale.sort(key=lambda q: self._aware(q.close_time) or now)
        stale = stale[: self.MAX_UPDATES_PER_RUN]
        logger.info("Domande nuove: %d. Previsioni da aggiornare: %d", len(new), len(stale))
        self.skip_previously_forecasted_questions = False
        try:
            return await super().forecast_questions(new + stale, return_exceptions)
        finally:
            self.skip_previously_forecasted_questions = True

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                try:
                    research = await AskNewsSearcher().call_preconfigured_version(
                        researcher, prompt
                    )
                except Exception as e:
                    logger.warning("AskNews non disponibile (%s): uso Google News RSS", str(e)[:150])
                    research = await self._free_news_research(question)
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif researcher == "keenable":
                research = await KeenableSearcher().invoke(question.question_text)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    async def _free_news_research(self, question: MetaculusQuestion) -> str:
        """Ripiego gratuito: 2 query brevi scritte dal modello leggero + titoli da Google News RSS."""
        queries = []
        is_numeric = isinstance(question, NumericQuestion)
        n_q = 3 if is_numeric else 2
        extra = (
            "The second query must find the most recent published value of the exact quantity asked "
            "(e.g. 'USD RUB official rate today', 'Turkey consumer confidence November'). "
            "The third query must target the analyst consensus estimate or official forecast "
            "for the exact figure asked (e.g. 'Nike Q2 EPS consensus estimate'). "
            if is_numeric else ""
        )
        try:
            q = await self.get_llm("parser", "llm").invoke(
                "Write " + str(n_q) + " short web news search queries (max 6 words each), one per line, "
                "no numbering, no quotes, to find the latest news relevant to this forecasting question. "
                + extra + "Question:\n"
                + question.question_text
            )
            queries = [l.strip(' -"*') for l in q.splitlines() if l.strip()][:n_q]
        except Exception as e:
            logger.warning("Query di ricerca non generate: %s", str(e)[:150])
        if not queries:
            queries = [" ".join(question.question_text.split()[:10])]
        lines = []
        for qq in queries:
            try:
                lines += await asyncio.to_thread(_google_news_rss, qq)
            except Exception as e:
                logger.warning("Google News RSS non disponibile: %s", str(e)[:150])
        if is_numeric:
            hit = any(_re.search(r"consensus|estimate|forecast|expected", l, _re.I) for l in lines)
            logger.info("Consenso analisti nei titoli: %s", "trovato" if hit else "non trovato")
        if not lines:
            return ""
        return "Recent news headlines (Google News RSS):\n" + "\n".join(dict.fromkeys(lines))

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {_today_str()}.

            Before answering you write:
            (0) A reference class of similar past situations and its historical base rate or typical values (how often comparable events happened, or what values they took, in a comparable time window). Start from this base rate, then adjust for the specifics and the news.
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        raw_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))
        decimal_pred = max(0.01, min(0.99, _calibrate(raw_pred)))
        logger.info("Probabilita' grezza %.3f -> calibrata %.3f", raw_pred, decimal_pred)

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {_today_str()}.

            Before answering you write:
            (0) A reference class of similar past situations and its historical base rate or typical values (how often comparable events happened, or what values they took, in a comparable time window). Start from this base rate, then adjust for the specifics and the news.
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {_today_str()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (0) A reference class of similar past situations and its historical base rate or typical values (how often comparable events happened, or what values they took, in a comparable time window). Start from this base rate, then adjust for the specifics and the news.
            (0b) The most recent known value of this exact quantity, with its date and source, taken from the background or the research. If none is given, say so explicitly and do not invent one. Unless there is strong specific evidence, keep the median close to this latest value (or to the analyst consensus, where one exists), and make the 10-90 range wide enough to cover the typical change of this quantity over the time left; widen it further if the latest value is unknown or stale.
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets. If an analyst consensus estimate or official forecast exists for this exact figure, state it with its date and source, the spread between estimates, and how far actual results have typically differed from consensus; check units and the exact definition (e.g. GAAP vs adjusted). Center your distribution near it unless the news gives a specific reason not to. If no consensus value is explicitly given in the research, say so and do not invent one, nor its spread or historical errors.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = _widen_percentiles(percentile_list, question)
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {_today_str()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (0) A reference class of similar past situations and its historical base rate or typical values (how often comparable events happened, or what values they took, in a comparable time window). Start from this base rate, then adjust for the specifics and the news.
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. The `llms=` block below is commented out to use
    # whichever default models forecasting-tools picks based on your env vars;
    # uncomment and edit to pin specific models.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=2,  # quota gratuita: 2 previsioni per domanda
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": FallbackLlm(
                GEMINI_MAIN_MODEL,
                GEMINI_LITE_MODEL,
                last_resort=GROQ_BACKUP,
                temperature=0.3,
                timeout=120,
                allowed_tries=1,
            ),
            "summarizer": FallbackLlm(GEMINI_LITE_MODEL, GROQ_BACKUP or GEMINI_LITE_MODEL, rpm_primary=12,
                                      rpm_backup=20, temperature=0, timeout=90, allowed_tries=1),
            "researcher": "asknews/news-summaries",
            "parser": ParserLlm(GEMINI_LITE_MODEL, GROQ_BACKUP or GEMINI_LITE_MODEL, rpm_primary=12,
                                rpm_backup=20, temperature=0, timeout=90, allowed_tries=1),
        },
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports
        # Market Pulse: domande sui mercati, bot ammessi ai premi. Spento di
        # default per non consumare quota durante il torneo principale; si
        # accende dalle variabili del repository, senza toccare il codice:
        #   MARKET_PULSE_ENABLED = "1"
        #   MARKET_PULSE_ID = "market-pulse-27q1" (vuoto = trimestre noto a
        #   forecasting-tools, oggi "market-pulse-26q4")
        if (os.getenv("MARKET_PULSE_ENABLED") or "0") == "1":
            market_pulse_id = (
                os.getenv("MARKET_PULSE_ID") or client.CURRENT_MARKET_PULSE_ID
            )
            try:
                market_pulse_reports = asyncio.run(
                    template_bot.forecast_on_tournament(
                        market_pulse_id, return_exceptions=True
                    )
                )
            except Exception as e:  # torneo non ancora aperto o id sbagliato
                logger.warning(
                    "Market Pulse '%s' saltato: %s", market_pulse_id, e
                )
                market_pulse_reports = []
            forecast_reports = forecast_reports + market_pulse_reports
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
