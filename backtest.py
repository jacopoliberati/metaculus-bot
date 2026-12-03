"""Backtest retrospettivo con vincoli temporali.

Prende domande BINARIE gia' risolte di un torneo FutureEval, fa girare la stessa pipeline del bot
(stessi prompt, stesso modello leggero, ricerca gratuita su Google News) come se fosse il giorno
di apertura della domanda: data nel prompt = data di apertura, notizie solo precedenti.
Non invia nulla a Metaculus. Salva solo numeri (id, date, probabilita', esito) in un CSV,
riprendendo da dove si era fermato.

Uso:
    python backtest.py --tournament 33022 --max-questions 40 --csv backtest/results.csv
"""
import argparse
import asyncio
import csv
import logging
import os
import statistics
from datetime import datetime, timezone

import main as M
from forecasting_tools import ApiFilter, BinaryQuestion, MetaculusClient

logger = logging.getLogger("backtest")

FIELDS = [
    "post_id", "tournament", "open_time", "close_time", "scheduled_resolution_time",
    "n_news", "p1", "p2", "p_mean", "outcome", "model", "prompt_version", "error",
]
PROMPT_VERSION = "base-rate-v1"


class BacktestBot(M.FallTemplateBot2026):
    async def run_research(self, question):
        return await self._free_news_research(question)


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not row.get("error"):
                    done.add(row["post_id"])
    return done


def iso(d):
    return d.isoformat() if d else ""


async def run(args):
    # In backtest niente calibrazione: vogliamo le probabilita' grezze.
    M.CALIB_A, M.CALIB_B = 1.0, 0.0
    model = M.GEMINI_LITE_MODEL
    bot = BacktestBot(
        research_reports_per_question=1,
        predictions_per_research_report=2,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        llms={
            "default": M.RateLimitedLlm(model, rpm=10, temperature=0.3, timeout=120, allowed_tries=1),
            "summarizer": M.RateLimitedLlm(model, rpm=10, temperature=0, timeout=90, allowed_tries=1),
            "researcher": "no_research",
            "parser": M.RateLimitedLlm(model, rpm=10, temperature=0, timeout=90, allowed_tries=1),
        },
    )

    client = MetaculusClient()
    tournament = int(args.tournament) if args.tournament.isdigit() else args.tournament
    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_types=["binary"],
        allowed_tournaments=[tournament],
        open_time_gt=datetime(2026, 6, 1, tzinfo=timezone.utc),
    )
    questions = await client.get_questions_matching_filter(
        api_filter, num_questions=500, error_if_question_target_missed=False
    )
    from collections import Counter
    logger.info("Diagnostica: %s", Counter(
        (type(q).__name__, str(getattr(q, "resolution_string", None))[:12], q.open_time is None)
        for q in questions).most_common(8))
    if questions:
        q0 = questions[0]
        logger.info("Esempio: post %s status=%s chiavi question=%s", q0.id_of_post,
                    getattr(q0, "state", None), sorted((q0.api_json.get("question") or {}).keys())[:40])
    usable = []
    for q in questions:
        if not isinstance(q, BinaryQuestion) or q.open_time is None:
            continue
        try:
            res = q.binary_resolution
        except Exception:
            continue
        if res is True or res is False:
            usable.append((q, res))
    usable.sort(key=lambda x: x[0].open_time)
    logger.info("Domande binarie risolte (si/no) trovate: %d", len(usable))

    done = load_done(args.csv)
    todo = [(q, r) for q, r in usable if str(q.id_of_post) not in done][: args.max_questions]
    logger.info("Gia' fatte: %d. Da fare in questa esecuzione: %d", len(done), len(todo))

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (q, res) in enumerate(todo, 1):
            M.NEWS_CUTOFF = q.open_time
            row = {
                "post_id": q.id_of_post, "tournament": args.tournament,
                "open_time": iso(q.open_time), "close_time": iso(q.close_time),
                "scheduled_resolution_time": iso(q.scheduled_resolution_time),
                "outcome": 1 if res else 0, "model": model, "prompt_version": PROMPT_VERSION,
                "n_news": 0, "p1": "", "p2": "", "p_mean": "", "error": "",
            }
            try:
                research = await bot._free_news_research(q)
                row["n_news"] = sum(1 for l in research.splitlines() if l.startswith("- "))
                p = []
                for _ in range(2):
                    pred = await bot._run_forecast_on_binary(q, research)
                    p.append(pred.prediction_value)
                row["p1"], row["p2"] = round(p[0], 4), round(p[1], 4)
                row["p_mean"] = round(statistics.mean(p), 4)
            except Exception as e:
                msg = str(e)
                row["error"] = type(e).__name__ + ": " + msg[:120].replace("\n", " ")
                logger.warning("Errore su %s: %s", q.id_of_post, row["error"])
                if "PerDay" in msg or "per day" in msg.lower():
                    w.writerow(row)
                    logger.warning("Quota giornaliera esaurita: mi fermo qui.")
                    break
            w.writerow(row)
            f.flush()
            logger.info("[%d/%d] post %s p=%s esito=%s notizie=%s", i, len(todo), q.id_of_post,
                        row["p_mean"], row["outcome"], row["n_news"])
    M.NEWS_CUTOFF = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tournament", default="33022")
    ap.add_argument("--max-questions", type=int, default=40)
    ap.add_argument("--csv", default="backtest/results.csv")
    asyncio.run(run(ap.parse_args()))
