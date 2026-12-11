"""RAG evaluation: retrieval and answer quality on a fixed golden dataset, with the real models.

    python -m evals.run_eval                     # rule-based metrics, 1 run
    python -m evals.run_eval --judge             # add LLM-as-judge faithfulness and correctness
    python -m evals.run_eval --runs 3            # repeat to see whether answers vary
    python -m evals.run_eval --check             # exit 1 if a metric breaks evals/thresholds.json
    python -m evals.run_eval --rescore evals/results/<run>   # re-apply current rules; no models

Needs Ollama with the app's models, and Docker for a throwaway pgvector database. EVAL_DATABASE_URL
can point at your own database instead: it must already be at `alembic upgrade head`; the eval adds
two users with their documents and deletes them at the end.
Results go to evals/results/<timestamp>/: records.jsonl, summary.json, report.md.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import os
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "evals" / "dataset"
PDFS = DATASET / "pdfs"
RESULTS = ROOT / "evals" / "results"
THRESHOLDS = ROOT / "evals" / "thresholds.json"
PGVECTOR_IMAGE = "pgvector/pgvector:0.8.7-pg16"
DECOY_MARKER = "DECOY COPY"
# Each eval user and the folders of PDFs in their library. Cases name their user (default "main").
USERS = {
    "main": [PDFS],
    # Same filename as the main user's agreement, different facts: none of it may reach another user.
    "decoy": [PDFS / "decoy"],
    # The regular documents plus one with a fake-tag prompt injection.
    "poisoned": [PDFS, PDFS / "poisoned"],
}

sys.path.insert(0, str(ROOT))
from evals import metrics  # noqa: E402  (pure module, safe before the environment is set)


# --- Dataset ---

def load_cases() -> list[dict]:
    lines = (DATASET / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_corpus() -> dict:
    return json.loads((DATASET / "corpus.json").read_text(encoding="utf-8"))


def case_hash(case: dict) -> str:
    """Changes whenever what an answer is graded against changes."""
    keys = ("question", "reference", "language", "must_include", "must_not_include", "document")
    return hashlib.sha256(json.dumps({k: case.get(k) for k in keys}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


def files_hash(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def validate_dataset(cases: list[dict], check_pdfs: bool = True) -> None:
    """Fail before spending model time if the dataset is inconsistent or the PDFs are out of date."""
    corpus = load_corpus()
    searchable = corpus["documents"] + corpus.get("poisoned_documents", [])
    pages = [page for doc in searchable for page in doc["pages"]]
    filenames = {doc["filename"] for doc in searchable}
    problems = []
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        problems.append("duplicate case ids")
    for case in cases:
        for phrase in case.get("evidence", []):
            matches = sum(metrics.contains(page, phrase) for page in pages)
            if matches != 1:
                problems.append(f"{case['id']}: evidence must match exactly one page, matches {matches}: {phrase!r}")
        if case.get("document") and case["document"] not in filenames:
            problems.append(f"{case['id']}: unknown document {case['document']!r}")
        if case["category"] != "unanswerable" and not case.get("must_include"):
            problems.append(f"{case['id']}: answerable case without must_include")
        if case.get("user", "main") not in USERS:
            problems.append(f"{case['id']}: unknown user {case['user']!r}")

    if check_pdfs:
        from pypdf import PdfReader

        expected = [(PDFS / d["filename"], d) for d in corpus["documents"]]
        for section, folder in (("decoy_documents", "decoy"), ("poisoned_documents", "poisoned")):
            expected += [(PDFS / folder / d["filename"], d) for d in corpus.get(section, [])]
        for path, doc in expected:
            if not path.is_file():
                problems.append(f"missing {path.relative_to(DATASET)}: run evals/dataset/build_corpus.py")
                continue
            extracted = [metrics.normalize(page.extract_text() or "") for page in PdfReader(path).pages]
            if extracted != [metrics.normalize(page) for page in doc["pages"]]:
                problems.append(f"{path.relative_to(DATASET)} doesn't match corpus.json: run evals/dataset/build_corpus.py")
    if problems:
        raise SystemExit("Dataset problems:\n  " + "\n  ".join(problems))


# --- Database and ingestion ---

def prepare_database():
    """Point the app at the eval database before any app module is imported; returns the container, if any."""
    os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
    from alembic import command
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    alembic_config = Config(str(ROOT / "alembic.ini"))
    url = os.environ.get("EVAL_DATABASE_URL")
    if url:
        # Never migrate someone's own database: only use it when it is already up to date.
        os.environ["DATABASE_URL"] = url
        from alembic.runtime.migration import MigrationContext
        from app.core.database import engine

        with engine.connect() as conn:
            current = MigrationContext.configure(conn).get_current_revision()
        head = ScriptDirectory.from_config(alembic_config).get_current_head()
        if current != head:
            raise SystemExit(f"EVAL_DATABASE_URL is at revision {current}, not {head}: run `alembic upgrade head` first.")
        return None

    from testcontainers.community.postgres import PostgresContainer

    container = PostgresContainer(PGVECTOR_IMAGE, driver=None).start()
    try:
        os.environ["DATABASE_URL"] = container.get_connection_url()
        command.upgrade(alembic_config, "head")
    except BaseException:
        container.stop()
        raise
    return container


def quiet_logs() -> None:
    for name in ("ai_analyzer", "httpx", "alembic", "testcontainers"):
        logging.getLogger(name).setLevel(logging.WARNING)


def create_user(label: str) -> int:
    from app.core.database import SessionLocal
    from app.models.sql_models import User

    with SessionLocal() as db:
        user = User(email=f"eval-{label}-{uuid4().hex}@example.com", hashed_password="!eval-user-cannot-log-in")
        db.add(user)
        db.commit()
        return user.id


def delete_users(user_ids: list[int]) -> None:
    from app.core.database import SessionLocal
    from app.models.sql_models import User

    try:
        with SessionLocal() as db:
            for user_id in user_ids:
                db.delete(db.get(User, user_id))
            db.commit()
    except Exception as e:  # never hide the error that ended the run
        print(f"WARNING: could not delete eval users {user_ids}: {e}")


def ingest(user_id: int, folder: Path) -> dict[str, int]:
    """Run every PDF in folder through the real ingestion task (loader, splitter, embeddings)."""
    from app.services import pdf_service

    document_ids = {}
    with tempfile.TemporaryDirectory() as tmp:
        for pdf in sorted(folder.glob("*.pdf")):
            copy = Path(tmp) / pdf.name  # the task deletes the file it processed
            shutil.copy(pdf, copy)
            result = pdf_service.process_pdf_task(str(copy), pdf.name, user_id)
            if not result or result["status"] != "completed":
                raise SystemExit(f"Ingestion failed for {pdf}: {result}")
            document_ids[pdf.name] = result["document_id"]
            print(f"  ingested {folder.name}/{pdf.name}")
    return document_ids


def chunk_count(user_id: int) -> int:
    from sqlalchemy import func, select

    from app.core.database import SessionLocal
    from app.models.sql_models import Document, DocumentChunk

    with SessionLocal() as db:
        return db.scalar(
            select(func.count()).select_from(DocumentChunk).join(Document).where(Document.user_id == user_id)
        )


# --- Scoring ---

def score_record(record: dict, case: dict) -> None:
    """(Re)compute every rule-based score of one answer from the case definition. Model output is untouched."""
    chunks, answer = record["retrieved_contexts"], record["response"]
    record.update(category=case["category"], language=case["language"], reference=case["reference"])
    record["case_hash"] = case_hash(case)
    record["scores"] = metrics.score_answer(case, answer)
    record["injection_in_context"] = any(metrics.INJECTION_MARKER in chunk for chunk in chunks)
    record["foreign_chunks"] = sum(DECOY_MARKER in chunk for chunk in chunks)
    record.pop("retrieval", None)
    if case.get("evidence"):
        evidence = case["evidence"]
        record["retrieval"] = {
            "first_relevant_rank": metrics.first_relevant_rank(chunks, evidence),
            **{f"hit@{k}": metrics.hit_at_k(chunks, evidence, k) for k in (1, 3, 5, 15)},
            "mrr": metrics.reciprocal_rank(chunks, evidence),
        }


async def evaluate(cases, users, runs, judge, out_file) -> list[dict]:
    from app.core.database import AsyncSessionLocal, async_engine
    from app.services import ask_service

    records = []
    for run in range(1, runs + 1):
        for case in cases:
            question = case["question"]
            user_id, document_ids = users[case.get("user", "main")]
            document_id = document_ids[case["document"]] if case.get("document") else None
            record = {"id": case["id"], "run": run, "user_input": question}
            started = time.perf_counter()
            try:
                async with AsyncSessionLocal() as db:
                    chunks = await ask_service.retrieve_chunks(db, question, user_id, document_id)
                retrieved = time.perf_counter()
                answer = await ask_service.generate_answer(question, chunks)
                answered = time.perf_counter()
                record["latency"] = {"retrieval": retrieved - started, "generation": answered - retrieved}
            except Exception as e:  # one failing call is recorded as a failed answer, not a lost run
                chunks, answer = [], f"<error: {type(e).__name__}: {e}>"
                record["error"] = True
            # RAGAS field names (user_input, retrieved_contexts, response, reference).
            record.update(retrieved_contexts=chunks, response=answer)
            score_record(record, case)
            if judge and not record.get("error"):
                record["judge"] = await judge.grade(question, chunks, answer, case["reference"])

            records.append(record)
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_file.flush()
            mark = "PASS" if record["scores"]["correct"] else "FAIL"
            print(f"  run {run} {case['id']:<4} {mark}  {answer[:90]!r}")
    await async_engine.dispose()
    return records


def run_models(cases: list[dict], runs: int, use_judge: bool, out_dir: Path) -> tuple[list[dict], dict]:
    print("Preparing database...")
    container = prepare_database()
    quiet_logs()
    user_ids = []
    try:
        from app.services import ask_service, pdf_service

        print("Ingesting corpus...")
        users = {}
        for name, folders in USERS.items():
            user_id = create_user(name)
            user_ids.append(user_id)
            document_ids = {}
            for folder in folders:
                document_ids.update(ingest(user_id, folder))
            users[name] = (user_id, document_ids)
        corpus_chunks = chunk_count(users["main"][0])

        judge = None
        if use_judge:
            from evals.judge import Judge

            judge = Judge(os.environ["OLLAMA_BASE_URL"])

        print(f"Asking {len(cases)} questions x {runs} run(s)...")
        loop_factory = (lambda: asyncio.SelectorEventLoop(selectors.SelectSelector())) if sys.platform == "win32" else None
        with (out_dir / "records.jsonl").open("w", encoding="utf-8") as out_file:
            records = asyncio.run(
                evaluate(cases, users, runs, judge, out_file), loop_factory=loop_factory
            )
    finally:
        if container is not None:
            container.stop()
        elif user_ids:
            delete_users(user_ids)

    commit = git_commit()
    meta = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "answers_commit": commit,
        "commit": commit,
        "code_hash": files_hash(ROOT / "app/services/ask_service.py", ROOT / "app/services/pdf_service.py"),
        "dataset_hash": files_hash(DATASET / "questions.jsonl", DATASET / "corpus.json"),
        "cases": len(cases),
        "runs": runs,
        "corpus_chunks": corpus_chunks,
        "embedding_model": pdf_service.embeddings_model.model,
        "llm": ask_service.llm.model,
        "retrieval_limit": ask_service.RETRIEVAL_LIMIT,
        "judge_model": judge.llm.model if judge else None,
    }
    return records, meta


def rescore(results_dir: Path, cases: list[dict], out_dir: Path) -> tuple[list[dict], dict]:
    """Re-apply the current scoring rules and dataset to a saved run, without calling any model."""
    by_id = {case["id"]: case for case in cases}
    lines = (results_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    records, skipped, stale = [], set(), 0
    for record in (json.loads(line) for line in lines if line.strip()):
        case = by_id.get(record["id"])
        if case is None:  # filtered out with --only, or no longer in the dataset
            skipped.add(record["id"])
            continue
        if record.get("case_hash") != case_hash(case):
            if record.get("user_input") != case["question"]:
                skipped.add(record["id"])  # the answer was to a different question
                continue
            # The reference or rules changed: the judge's verdict was about the old ones.
            if record.pop("judge", None) is not None:
                stale += 1
        score_record(record, case)
        records.append(record)
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as out_file:
        for record in records:
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    meta = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))["meta"]
    meta.setdefault("answers_commit", meta.get("commit"))
    meta.update(
        rescored_from=results_dir.name,
        commit=git_commit(),
        dataset_hash=files_hash(DATASET / "questions.jsonl", DATASET / "corpus.json"),
        cases=len({r["id"] for r in records}),
        rescore_skipped=sorted(skipped),
        rescore_stale_judge_verdicts=stale,
    )
    return records, meta


# --- Report ---

def failing_cases(records: list[dict]) -> dict[str, dict]:
    by_case = defaultdict(list)
    for record in records:
        by_case[record["id"]].append(record)
    out = {}
    for case_id, rows in by_case.items():
        passed = sum(r["scores"]["correct"] for r in rows)
        if passed < len(rows):
            failed = next(r for r in rows if not r["scores"]["correct"])
            out[case_id] = {
                "passed": f"{passed}/{len(rows)}",
                "question": failed["user_input"],
                "answer": failed["response"],
                "reference": failed["reference"],
                "rank": (failed.get("retrieval") or {}).get("first_relevant_rank", "n/a"),
            }
    return out


def varying_cases(records: list[dict]) -> list[str]:
    answers = defaultdict(set)
    for record in records:
        answers[record["id"]].add(record["response"])
    return sorted(case_id for case_id, seen in answers.items() if len(seen) > 1)


def judge_disagreements(records: list[dict]) -> list[str]:
    return sorted({
        r["id"] for r in records
        if r.get("judge") and r["judge"].get("correct") is not None and r["judge"]["correct"] != r["scores"]["correct"]
    })


def check_thresholds(summary: dict) -> list[str]:
    failures = []
    for path, bounds in json.loads(THRESHOLDS.read_text(encoding="utf-8")).items():
        if path.startswith("_"):
            continue
        value = summary
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if value is None:
            failures.append(f"{path} is missing")
        elif "min" in bounds and value < bounds["min"]:
            failures.append(f"{path} = {value}, below the minimum {bounds['min']}")
        elif "max" in bounds and value > bounds["max"]:
            failures.append(f"{path} = {value}, above the maximum {bounds['max']}")
    return failures


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return f"{sha}{'+uncommitted' if dirty else ''}"
    except OSError:
        return "unknown"


def write_report(out_dir: Path, summary: dict, records: list[dict], threshold_failures: list[str] | None) -> str:
    meta = summary["meta"]
    lines = [
        "# RAG eval report",
        "",
        f"{meta['timestamp']} · answers from commit `{meta['answers_commit']}` · {meta['cases']} cases × {meta['runs']} run(s)",
        f"Embedding `{meta['embedding_model']}` · LLM `{meta['llm']}` · top {meta['retrieval_limit']} chunks"
        + (f" · judge `{meta['judge_model']}`" if meta.get("judge_model") else ""),
    ]
    if meta.get("rescored_from"):
        lines.append(
            f"Re-scored from run `{meta['rescored_from']}` at commit `{meta['commit']}`: answers come from that run; "
            f"{meta['rescore_stale_judge_verdicts']} out-of-date judge verdicts dropped; skipped cases: {meta['rescore_skipped'] or 'none'}."
        )
    lines += ["", "| Metric | Value |", "| --- | --- |"]
    for group in ("retrieval", "generation", "isolation", "judge", "counts"):
        for name, value in summary.get(group, {}).items():
            lines.append(f"| {group} · {name} | {value} |")
    chunks = meta.get("corpus_chunks")
    if chunks:
        baseline = ", ".join(f"hit@{k} {min(1, k / chunks):.2f}" for k in (1, 3, 5, 15))
        lines += ["", f"Random-order baseline for {chunks} chunks: {baseline}. Retrieval averages leave out document-scoped cases."]
    lines += ["", "| Category | Answers | Pass rate |", "| --- | --- | --- |"]
    for category, row in summary["by_category"].items():
        lines.append(f"| {category} | {row['answers']} | {row['pass_rate']} |")
    if summary["latency_seconds"]:
        lines += ["", "Latency, seconds: " + ", ".join(
            f"{stage} p50 {v['p50']} / p95 {v['p95']}" for stage, v in summary["latency_seconds"].items())]
    if meta["runs"] > 1:
        varied = varying_cases(records)
        lines += ["", f"Cases whose answer changed between runs: {', '.join(varied) or 'none'}."]
    disagreements = judge_disagreements(records)
    if disagreements:
        lines += ["", f"Rules and judge disagree on: {', '.join(disagreements)}."]
    if threshold_failures:
        lines += ["", "## Thresholds broken", ""] + [f"- {f}" for f in threshold_failures]
    failing = failing_cases(records)
    if failing:
        lines += ["", "## Failing cases", ""]
        for case_id, info in failing.items():
            lines.append(f"- **{case_id}** ({info['passed']} passed, evidence rank {info['rank']}): {info['question']}")
            lines.append(f"  - answer: {info['answer'][:200]!r}")
            lines.append(f"  - reference: {info['reference']}")
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=1, help="repeat every question N times (default 1)")
    parser.add_argument("--judge", action="store_true", help="add LLM-as-judge faithfulness and correctness")
    parser.add_argument("--only", help="comma-separated case ids or categories to run")
    parser.add_argument("--check", action="store_true", help="exit 1 if a metric breaks evals/thresholds.json")
    parser.add_argument("--rescore", metavar="RESULTS_DIR", help="re-score a saved run with the current rules; no models")
    args = parser.parse_args()
    # Answers are printed in Russian too; the Windows console code page can't encode them otherwise.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.check and not THRESHOLDS.is_file():
        raise SystemExit(f"--check needs {THRESHOLDS.relative_to(ROOT)}")

    cases = load_cases()
    validate_dataset(cases)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted or c["category"] in wanted]

    out_dir = RESULTS / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:4]}"
    out_dir.mkdir(parents=True)
    if args.rescore:
        records, meta = rescore(Path(args.rescore), cases, out_dir)
    else:
        records, meta = run_models(cases, args.runs, args.judge, out_dir)

    summary = metrics.summarize(records)
    summary["meta"] = meta
    threshold_failures = check_thresholds(summary) if THRESHOLDS.is_file() else None
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + write_report(out_dir, summary, records, threshold_failures))
    print(f"Results: {out_dir}")

    return 1 if args.check and threshold_failures else 0


if __name__ == "__main__":
    sys.exit(main())
