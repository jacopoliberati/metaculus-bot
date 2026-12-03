"""Backtest retrospettivo con vincoli temporali.

Fa girare la stessa pipeline del bot (stessi prompt, stesso modello leggero, ricerca gratuita
su Google News) su domande BINARIE gia' risolte, come se fosse il giorno di apertura:
data nel prompt = data di apertura, notizie solo precedenti. Non invia nulla da nessuna parte.
Salva solo numeri (id, date, probabilita', esito) in un CSV, riprendendo da dove si era fermato.

Fonti:
  --source manifold   mercati binari risolti di Manifold (API pubblica; uso personale e
                      non commerciale consentito dai termini dell'API)
  --source metaculus  tornei bot di Metaculus (l'API oscura l'esito ai bot: oggi non utilizzabile)

Uso:
    python backtest.py --source manifold --max-questions 40 --csv backtest/results_manifold.csv
"""
import argparse
import asyncio
import csv
import logging
import os
import re
import statistics
from datetime import datetime, timezone

import requests

import main as M
from forecasting_tools import ApiFilter, BinaryQuestion, MetaculusClient

logger = logging.getLogger("backtest")

FIELDS = [
    "post_id", "tournament", "open_time", "close_time", "scheduled_resolution_time",
    "n_news", "p1", "p2", "p_mean", "outcome", "model", "prompt_version", "error",
    "p_groq", "p_openrouter", "p_mistral",
]
# Modelli gratuiti aggiuntivi per l'insieme (una previsione ciascuno; anche l'estrazione
# della probabilita' la fa lo stesso modello, per non consumare quota Gemini).
ENSEMBLE = [
    ("groq", os.getenv("GROQ_MODEL") or "groq/openai/gpt-oss-120b", "GROQ_API_KEY", 20),
    ("openrouter", os.getenv("OPENROUTER_MODEL") or "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
     "OPENROUTER_API_KEY", 10),
    ("mistral", os.getenv("MISTRAL_MODEL") or "mistral/mistral-small-latest", "MISTRAL_API_KEY", 20),
]
DAILY_LIMIT = ("perday", "per day", "per-day", "daily", "free-models-per-day", "quota")
# Errori permanenti (chiave errata, modello inesistente, piano non attivo): il modello viene
# segnato "na" sulla domanda, cosi' la domanda non resta in sospeso per sempre.
PERMANENT = ("401", "403", "404", "subscription", "billing", "not found", "invalid api key")
PROMPT_VERSION = "base-rate-v1"
START = datetime(2026, 6, 1, tzinfo=timezone.utc)

MF = "https://api.manifold.markets/v0"
# Argomenti esclusi (sport, mercati personali o sulla piattaforma stessa).
MF_EXCLUDE_TOPICS = ("sport", "nfl", "nba", "mlb", "nhl", "soccer", "football", "tennis", "f1",
                     "cricket", "esports", "chess", "personal", "manifold", "fun", "meme", "whale",
                     "daily-coinflip", "stock-picking-contest", "nonpredictive", "unranked")
MF_SELF_REF = re.compile(r"\b(I|me|my|I'm|I'll)\b|@|this market|manifold|mana\b", re.I)
MF_LEAK = re.compile(r"resolv\w* (yes|no)|\bedit\b|\bupdate\b|resolved", re.I)


class BacktestBot(M.FallTemplateBot2026):
    async def run_research(self, question):
        return await self._free_news_research(question)


def active_ensemble():
    return [e for e in ENSEMBLE if os.getenv(e[2])]


def load_done(path):
    """Una domanda e' fatta se ha la previsione Gemini e quelle di tutti i modelli attivi.
    Se il CSV ha l'intestazione vecchia, la riscrive con le colonne nuove (vuote)."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows, header = list(rd), rd.fieldnames or []
    if header != FIELDS:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
    names = [e[0] for e in active_ensemble()]
    for row in rows:
        if not row.get("error") and row.get("p_mean") and all(row.get("p_" + n) for n in names):
            done.add(row["post_id"])
    return done


def iso(d):
    return d.isoformat() if d else ""


def ms(t):
    return datetime.fromtimestamp(t / 1000, tz=timezone.utc) if t else None


async def metaculus_todo(args, done):
    client = MetaculusClient()
    t = int(args.tournament) if args.tournament.isdigit() else args.tournament
    qs = await client.get_questions_matching_filter(
        ApiFilter(allowed_statuses=["resolved"], allowed_types=["binary"],
                  allowed_tournaments=[t], open_time_gt=START),
        num_questions=500, error_if_question_target_missed=False)
    qs = sorted([q for q in qs if isinstance(q, BinaryQuestion) and q.open_time], key=lambda q: q.open_time)
    todo, missing = [], 0
    for q in qs:
        if len(todo) >= args.max_questions:
            break
        if str(q.id_of_post) in done:
            continue
        full = await asyncio.to_thread(client.get_question_by_post_id, q.id_of_post)
        res = full.binary_resolution
        if res is True or res is False:
            todo.append((str(q.id_of_post), full, 1 if res else 0))
        else:
            missing += 1
            if missing >= 5 and not todo:
                logger.warning("L'API di Metaculus non restituisce l'esito: fonte non utilizzabile.")
                break
    return todo


def _get(url, params=None):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def manifold_todo(args, done):
    """Mercati binari risolti SI/NO, creati dal 1 giugno 2026, con almeno 20 scommettitori,
    orizzonte 1-30 giorni, esclusi sport e mercati personali; al massimo 3 per tema simile."""
    cands, before = [], None
    while True:
        params = {"term": "", "sort": "newest", "filter": "resolved", "contractType": "BINARY", "limit": 1000}
        if before:
            params["beforeTime"] = before
        page = _get(MF + "/search-markets", params)
        if not page:
            break
        for m in page:
            if m.get("createdTime", 0) < START.timestamp() * 1000:
                continue
            if m.get("resolution") not in ("YES", "NO") or (m.get("uniqueBettorCount") or 0) < 20:
                continue
            if m.get("token") == "CASH":
                continue
            days = ((m.get("closeTime") or 0) - m["createdTime"]) / 86400000
            if not (1 <= days <= 30) or MF_SELF_REF.search(m.get("question", "")):
                continue
            cands.append(m)
        before = page[-1]["createdTime"]
        if before < START.timestamp() * 1000 or len(page) < 1000:
            break
    cands.sort(key=lambda m: m["createdTime"])
    logger.info("Manifold: %d mercati candidati prima dei controlli sul dettaglio", len(cands))
    todo, seen_stems = [], {}
    for m in cands:
        if len(todo) >= args.max_questions:
            break
        pid = "mf_" + m["id"]
        stem = " ".join(re.sub(r"[^a-z ]", "", m["question"].lower()).split()[:5])
        if pid in done:
            seen_stems[stem] = seen_stems.get(stem, 0) + 1
            continue
        if seen_stems.get(stem, 0) >= 3:
            continue
        try:
            full = _get(MF + "/market/" + m["id"])
        except Exception as e:
            logger.warning("Dettaglio Manifold non leggibile %s: %s", m["id"], str(e)[:100])
            continue
        topics = " ".join(full.get("groupSlugs") or []).lower()
        if any(x in topics for x in MF_EXCLUDE_TOPICS):
            continue
        desc = (full.get("textDescription") or "").strip()
        if MF_LEAK.search(desc):
            continue  # descrizione forse modificata dopo l'apertura
        seen_stems[stem] = seen_stems.get(stem, 0) + 1
        q = BinaryQuestion(
            question_text=m["question"], background_info="",
            resolution_criteria=desc[:1500] or "Resolves according to the question title.",
            fine_print="", open_time=ms(m["createdTime"]), close_time=ms(m.get("closeTime")),
            page_url=m.get("url"), id_of_post=None,
        )
        todo.append((pid, q, 1 if m["resolution"] == "YES" else 0))
    return todo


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
    gem_default, gem_parser = bot.get_llm("default", "llm"), bot.get_llm("parser", "llm")
    disabled = {}
    logger.info("Modelli aggiuntivi attivi: %s", [e[1] for e in active_ensemble()])
    done = load_done(args.csv)
    if args.source == "manifold":
        todo = await asyncio.to_thread(manifold_todo, args, done)
        label = "manifold"
    else:
        todo = await metaculus_todo(args, done)
        label = args.tournament
    logger.info("Gia' fatte: %d. Da fare in questa esecuzione: %d", len(done), len(todo))

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (pid, q, outcome) in enumerate(todo, 1):
            M.NEWS_CUTOFF = q.open_time
            row = {
                "post_id": pid, "tournament": label,
                "open_time": iso(q.open_time), "close_time": iso(q.close_time),
                "scheduled_resolution_time": iso(q.scheduled_resolution_time),
                "outcome": outcome, "model": model, "prompt_version": PROMPT_VERSION,
                "n_news": 0, "p1": "", "p2": "", "p_mean": "", "error": "",
                "p_groq": "", "p_openrouter": "", "p_mistral": "",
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
                for name, model_id, _, rpm in active_ensemble():
                    if name in disabled:
                        if disabled[name] == "permanent":
                            row["p_" + name] = "na"
                        continue
                    llm = M.RateLimitedLlm(model_id, rpm=rpm, temperature=0.3, timeout=180, allowed_tries=1)
                    bot.set_llm(llm, "default")
                    bot.set_llm(llm, "parser")
                    try:
                        pred = await bot._run_forecast_on_binary(q, research)
                        row["p_" + name] = round(pred.prediction_value, 4)
                    except Exception as e:
                        em = str(e)
                        logger.warning("%s non disponibile su %s: %s", name, pid, em[:160].replace("\n", " "))
                        if any(k in em.lower() for k in PERMANENT):
                            disabled[name] = "permanent"
                            row["p_" + name] = "na"
                            logger.warning("%s disattivato: errore permanente", name)
                        elif any(k in em.lower() for k in DAILY_LIMIT):
                            disabled[name] = "daily"
                            logger.warning("%s disattivato per oggi: quota esaurita", name)
                    finally:
                        bot.set_llm(gem_default, "default")
                        bot.set_llm(gem_parser, "parser")
            except Exception as e:
                msg = str(e)
                row["error"] = type(e).__name__ + ": " + msg[:120].replace("\n", " ")
                logger.warning("Errore su %s: %s", pid, row["error"])
                if "PerDay" in msg or "per day" in msg.lower():
                    w.writerow(row)
                    logger.warning("Quota giornaliera esaurita: mi fermo qui.")
                    break
            w.writerow(row)
            f.flush()
            logger.info("[%d/%d] %s gemini=%s groq=%s openrouter=%s mistral=%s esito=%s notizie=%s",
                        i, len(todo), pid, row["p_mean"], row["p_groq"], row["p_openrouter"],
                        row["p_mistral"], row["outcome"], row["n_news"])
    M.NEWS_CUTOFF = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["manifold", "metaculus"], default="manifold")
    ap.add_argument("--tournament", default="33022")
    ap.add_argument("--max-questions", type=int, default=40)
    ap.add_argument("--csv", default="backtest/results_manifold.csv")
    asyncio.run(run(ap.parse_args()))
"""Backtest retrospettivo con vincoli temporali.

Fa girare la stessa pipeline del bot (stessi prompt, stesso modello leggero, ricerca gratuita
su Google News) su domande BINARIE gia' risolte, come se fosse il giorno di apertura:
data nel prompt = data di apertura, notizie solo precedenti. Non invia nulla da nessuna parte.
Salva solo numeri (id, date, probabilita', esito) in un CSV, riprendendo da dove si era fermato.

Fonti:
  --source manifold   mercati binari risolti di Manifold (API pubblica; uso personale e
                      non commerciale consentito dai termini dell'API)
  --source metaculus  tornei bot di Metaculus (l'API oscura l'esito ai bot: oggi non utilizzabile)

Uso:
    python backtest.py --source manifold --max-questions 40 --csv backtest/results_manifold.csv
"""
import argparse
import asyncio
import csv
import logging
import os
import re
import statistics
from datetime import datetime, timezone

import requests

import main as M
from forecasting_tools import ApiFilter, BinaryQuestion, MetaculusClient

logger = logging.getLogger("backtest")

FIELDS = [
    "post_id", "tournament", "open_time", "close_time", "scheduled_resolution_time",
    "n_news", "p1", "p2", "p_mean", "outcome", "model", "prompt_version", "error",
    "p_groq", "p_openrouter", "p_mistral",
]
# Modelli gratuiti aggiuntivi per l'insieme (una previsione ciascuno; anche l'estrazione
# della probabilita' la fa lo stesso modello, per non consumare quota Gemini).
ENSEMBLE = [
    ("groq", os.getenv("GROQ_MODEL") or "groq/openai/gpt-oss-120b", "GROQ_API_KEY", 20),
    ("openrouter", os.getenv("OPENROUTER_MODEL") or "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
     "OPENROUTER_API_KEY", 10),
    ("mistral", os.getenv("MISTRAL_MODEL") or "mistral/mistral-small-latest", "MISTRAL_API_KEY", 20),
]
DAILY_LIMIT = ("perday", "per day", "per-day", "daily", "free-models-per-day", "quota")
PROMPT_VERSION = "base-rate-v1"
START = datetime(2026, 6, 1, tzinfo=timezone.utc)

MF = "https://api.manifold.markets/v0"
# Argomenti esclusi (sport, mercati personali o sulla piattaforma stessa).
MF_EXCLUDE_TOPICS = ("sport", "nfl", "nba", "mlb", "nhl", "soccer", "football", "tennis", "f1",
                     "cricket", "esports", "chess", "personal", "manifold", "fun", "meme", "whale",
                     "daily-coinflip", "stock-picking-contest", "nonpredictive", "unranked")
MF_SELF_REF = re.compile(r"\b(I|me|my|I'm|I'll)\b|@|this market|manifold|mana\b", re.I)
MF_LEAK = re.compile(r"resolv\w* (yes|no)|\bedit\b|\bupdate\b|resolved", re.I)


class BacktestBot(M.FallTemplateBot2026):
    async def run_research(self, question):
        return await self._free_news_research(question)


def active_ensemble():
    return [e for e in ENSEMBLE if os.getenv(e[2])]


def load_done(path):
    """Una domanda e' fatta se ha la previsione Gemini e quelle di tutti i modelli attivi.
    Se il CSV ha l'intestazione vecchia, la riscrive con le colonne nuove (vuote)."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        rows, header = list(rd), rd.fieldnames or []
    if header != FIELDS:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
    names = [e[0] for e in active_ensemble()]
    for row in rows:
        if not row.get("error") and row.get("p_mean") and all(row.get("p_" + n) for n in names):
            done.add(row["post_id"])
    return done


def iso(d):
    return d.isoformat() if d else ""


def ms(t):
    return datetime.fromtimestamp(t / 1000, tz=timezone.utc) if t else None


async def metaculus_todo(args, done):
    client = MetaculusClient()
    t = int(args.tournament) if args.tournament.isdigit() else args.tournament
    qs = await client.get_questions_matching_filter(
        ApiFilter(allowed_statuses=["resolved"], allowed_types=["binary"],
                  allowed_tournaments=[t], open_time_gt=START),
        num_questions=500, error_if_question_target_missed=False)
    qs = sorted([q for q in qs if isinstance(q, BinaryQuestion) and q.open_time], key=lambda q: q.open_time)
    todo, missing = [], 0
    for q in qs:
        if len(todo) >= args.max_questions:
            break
        if str(q.id_of_post) in done:
            continue
        full = await asyncio.to_thread(client.get_question_by_post_id, q.id_of_post)
        res = full.binary_resolution
        if res is True or res is False:
            todo.append((str(q.id_of_post), full, 1 if res else 0))
        else:
            missing += 1
            if missing >= 5 and not todo:
                logger.warning("L'API di Metaculus non restituisce l'esito: fonte non utilizzabile.")
                break
    return todo


def _get(url, params=None):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def manifold_todo(args, done):
    """Mercati binari risolti SI/NO, creati dal 1 giugno 2026, con almeno 20 scommettitori,
    orizzonte 1-30 giorni, esclusi sport e mercati personali; al massimo 3 per tema simile."""
    cands, before = [], None
    while True:
        params = {"term": "", "sort": "newest", "filter": "resolved", "contractType": "BINARY", "limit": 1000}
        if before:
            params["beforeTime"] = before
        page = _get(MF + "/search-markets", params)
        if not page:
            break
        for m in page:
            if m.get("createdTime", 0) < START.timestamp() * 1000:
                continue
            if m.get("resolution") not in ("YES", "NO") or (m.get("uniqueBettorCount") or 0) < 20:
                continue
            if m.get("token") == "CASH":
                continue
            days = ((m.get("closeTime") or 0) - m["createdTime"]) / 86400000
            if not (1 <= days <= 30) or MF_SELF_REF.search(m.get("question", "")):
                continue
            cands.append(m)
        before = page[-1]["createdTime"]
        if before < START.timestamp() * 1000 or len(page) < 1000:
            break
    cands.sort(key=lambda m: m["createdTime"])
    logger.info("Manifold: %d mercati candidati prima dei controlli sul dettaglio", len(cands))
    todo, seen_stems = [], {}
    for m in cands:
        if len(todo) >= args.max_questions:
            break
        pid = "mf_" + m["id"]
        stem = " ".join(re.sub(r"[^a-z ]", "", m["question"].lower()).split()[:5])
        if pid in done:
            seen_stems[stem] = seen_stems.get(stem, 0) + 1
            continue
        if seen_stems.get(stem, 0) >= 3:
            continue
        try:
            full = _get(MF + "/market/" + m["id"])
        except Exception as e:
            logger.warning("Dettaglio Manifold non leggibile %s: %s", m["id"], str(e)[:100])
            continue
        topics = " ".join(full.get("groupSlugs") or []).lower()
        if any(x in topics for x in MF_EXCLUDE_TOPICS):
            continue
        desc = (full.get("textDescription") or "").strip()
        if MF_LEAK.search(desc):
            continue  # descrizione forse modificata dopo l'apertura
        seen_stems[stem] = seen_stems.get(stem, 0) + 1
        q = BinaryQuestion(
            question_text=m["question"], background_info="",
            resolution_criteria=desc[:1500] or "Resolves according to the question title.",
            fine_print="", open_time=ms(m["createdTime"]), close_time=ms(m.get("closeTime")),
            page_url=m.get("url"), id_of_post=None,
        )
        todo.append((pid, q, 1 if m["resolution"] == "YES" else 0))
    return todo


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
    gem_default, gem_parser = bot.get_llm("default", "llm"), bot.get_llm("parser", "llm")
    disabled = set()
    logger.info("Modelli aggiuntivi attivi: %s", [e[1] for e in active_ensemble()])
    done = load_done(args.csv)
    if args.source == "manifold":
        todo = await asyncio.to_thread(manifold_todo, args, done)
        label = "manifold"
    else:
        todo = await metaculus_todo(args, done)
        label = args.tournament
    logger.info("Gia' fatte: %d. Da fare in questa esecuzione: %d", len(done), len(todo))

    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (pid, q, outcome) in enumerate(todo, 1):
            M.NEWS_CUTOFF = q.open_time
            row = {
                "post_id": pid, "tournament": label,
                "open_time": iso(q.open_time), "close_time": iso(q.close_time),
                "scheduled_resolution_time": iso(q.scheduled_resolution_time),
                "outcome": outcome, "model": model, "prompt_version": PROMPT_VERSION,
                "n_news": 0, "p1": "", "p2": "", "p_mean": "", "error": "",
                "p_groq": "", "p_openrouter": "", "p_mistral": "",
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
                for name, model_id, _, rpm in active_ensemble():
                    if name in disabled:
                        continue
                    llm = M.RateLimitedLlm(model_id, rpm=rpm, temperature=0.3, timeout=180, allowed_tries=1)
                    bot.set_llm(llm, "default")
                    bot.set_llm(llm, "parser")
                    try:
                        pred = await bot._run_forecast_on_binary(q, research)
                        row["p_" + name] = round(pred.prediction_value, 4)
                    except Exception as e:
                        em = str(e)
                        logger.warning("%s non disponibile su %s: %s", name, pid, em[:160].replace("\n", " "))
                        if any(k in em.lower() for k in DAILY_LIMIT) or "401" in em or "404" in em:
                            disabled.add(name)
                            logger.warning("%s disattivato per il resto dell'esecuzione", name)
                    finally:
                        bot.set_llm(gem_default, "default")
                        bot.set_llm(gem_parser, "parser")
            except Exception as e:
                msg = str(e)
                row["error"] = type(e).__name__ + ": " + msg[:120].replace("\n", " ")
                logger.warning("Errore su %s: %s", pid, row["error"])
                if "PerDay" in msg or "per day" in msg.lower():
                    w.writerow(row)
                    logger.warning("Quota giornaliera esaurita: mi fermo qui.")
                    break
            w.writerow(row)
            f.flush()
            logger.info("[%d/%d] %s gemini=%s groq=%s openrouter=%s mistral=%s esito=%s notizie=%s",
                        i, len(todo), pid, row["p_mean"], row["p_groq"], row["p_openrouter"],
                        row["p_mistral"], row["outcome"], row["n_news"])
    M.NEWS_CUTOFF = None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["manifold", "metaculus"], default="manifold")
    ap.add_argument("--tournament", default="33022")
    ap.add_argument("--max-questions", type=int, default=40)
    ap.add_argument("--csv", default="backtest/results_manifold.csv")
    asyncio.run(run(ap.parse_args()))
