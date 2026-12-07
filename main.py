import logging
import os
import json
import math
from pathlib import Path

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI
from inngest.experimental import ai

from data_loader import (
    embed_text,
    read_questions_json,
    read_pdf_text,
    chunk_resume,
)
from vector_db import QdrantStorage
from custom_types import (
    RAGUpsertResult,
    RagQuestion,
    RagQuestions,
    ResumeChunks,
    RetrievedQuestions,
    Interview,
)


load_dotenv()

logger = logging.getLogger("uvicorn")

inngest_client = inngest.Inngest(
    app_id="rag_mock_interviewer",
    logger=logger,
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

# Shared directory for completed interview results.
RESULTS_DIR = Path(__file__).resolve().parent / "interview_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# How many questions to embed + upsert per Inngest step.
BATCH_SIZE = 200
QUESTIONS_COLLECTION = "questions"

# Retrieval settings.
TOP_K_PER_SEARCH = 5          # per resume chunk
JD_PER_QUERY_TOP_K = 30       # JD candidate pool per split query
RESUME_QUESTION_LIMIT = 15    # resume-derived questions
JD_QUESTION_LIMIT = 15        # JD-derived questions
FINAL_QUESTIONS = 30
MMR_LAMBDA = 0.7
JD_SPLIT_MAX_CHARS = 1000     # JDs longer than this are kept as a single query


def normalize_question_id(raw_id: str | None) -> str:
    """Return a clean string id: stripped of whitespace and surrounding [ ] brackets.

    Returns "" for None so callers can skip missing ids with a simple truthiness check.
    """
    if raw_id is None:
        return ""
    return str(raw_id).strip().strip("[]").strip()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Pure-Python cosine similarity, safe for zero-length / missing vectors.

    Returns 0.0 if either vector is empty or has zero magnitude.
    """
    if not a or not b:
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def split_jd_into_queries(jd_text: str) -> list[str]:
    """
    Split a JD into per-topic query strings.

    - JDs longer than JD_SPLIT_MAX_CHARS (1,000 characters) are treated as prose
      and returned as a single query.
    - Shorter JDs are split on newlines, commas, semicolons and bullets, so a
      pasted skills list becomes one query per skill. Fragments under 3
      characters are dropped.
    - Returns [] for empty input; otherwise at least one non-empty query
      (the whole text, if splitting leaves nothing).
    """
    if not jd_text:
        return []

    if len(jd_text) > JD_SPLIT_MAX_CHARS:
        return [jd_text]

    raw_parts = (
        jd_text.replace("\n", ",")
        .replace(";", ",")
        .replace("•", ",")
        .replace("·", ",")
        .split(",")
    )

    parts = [p.strip(" .\t-*") for p in raw_parts]
    parts = [p for p in parts if len(p) >= 3]

    return parts or [jd_text]


def mmr_select(
        candidates: list[dict],
        limit: int,
        lambda_: float = MMR_LAMBDA,
) -> list[dict]:
    """
    Maximal Marginal Relevance selection.

    Greedily picks the candidate with the highest
        lambda_ * relevance - (1 - lambda_) * max_similarity_to_already_selected
    where relevance is the Qdrant score min-max normalized to [0, 1] across the
    candidates, and similarity is the cosine similarity between question embeddings.

    `candidates` are Qdrant hit dicts with at least:
        - "id": normalized question id
        - "score": Qdrant similarity
        - "question": question text (from payload)
    and optionally:
        - "vector": the question's stored embedding. If every candidate has one,
          it is reused; otherwise all candidates are re-embedded with embed_text.

    If embedding fails or returns the wrong count, falls back to plain
    relevance ordering.

    Returns up to `limit` candidates in selection order.
    """
    if not candidates or limit <= 0:
        return []

    # Normalize relevance scores into [0, 1].
    scores = [float(c.get("score", 0.0)) for c in candidates]
    min_score = min(scores)
    max_score = max(scores)
    span = max_score - min_score

    def norm_relevance(score: float) -> float:
        if span <= 0.0:
            return 0.0
        return (score - min_score) / span

    # Reuse the vectors Qdrant already stored; only embed if any are missing.
    if all(c.get("vector") for c in candidates):
        embeddings = [c["vector"] for c in candidates]
    else:
        texts = [str(c.get("question", "")) for c in candidates]
        try:
            embeddings = embed_text(texts)
        except Exception as exc:
            logger.warning(
                "MMR embedding failed, falling back to relevance ordering: %s",
                exc,
            )
            ordered = sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True)
            return ordered[:limit]

    if len(embeddings) != len(candidates):
        logger.warning(
            "MMR embedding count mismatch: candidates=%d embeddings=%d",
            len(candidates),
            len(embeddings),
        )
        ordered = sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True)
        return ordered[:limit]

    selected_indices: list[int] = []
    selected_vectors: list[list[float]] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_indices) < limit:
        best_idx = None
        best_mmr = -float("inf")

        for idx in remaining:
            relevance = norm_relevance(scores[idx])

            if selected_vectors:
                max_sim = 0.0
                for sel_vec in selected_vectors:
                    sim = cosine_similarity(embeddings[idx], sel_vec)
                    if sim > max_sim:
                        max_sim = sim
            else:
                max_sim = 0.0

            mmr = lambda_ * relevance - (1.0 - lambda_) * max_sim

            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        selected_vectors.append(embeddings[best_idx])
        remaining.remove(best_idx)

    return [candidates[i] for i in selected_indices]


# =====================================================================================
# Ingest the question bank (run once, or again after updating questions.json)
# Trigger: rag/questions_ingest
# =====================================================================================

@inngest_client.create_function(
    fn_id="RAG: ingest questions",
    trigger=inngest.TriggerEvent(event="rag/questions_ingest"),
)
async def rag_ingest_questions(ctx: inngest.Context):
    """Load the question bank JSON, then embed and upsert it into Qdrant in batches.

    One Inngest step loads the file; one step per BATCH_SIZE questions embeds and
    upserts, so a failed batch retries on its own without redoing the others.
    """

    def _load(ctx: inngest.Context) -> RagQuestions:
        json_path = ctx.event.data["file_path"]
        qs = read_questions_json(json_path)
        return RagQuestions(questions=qs)

    def _upsert(batch: list[RagQuestion]) -> RAGUpsertResult:
        vectors = embed_text([q.question for q in batch])
        ids = [q.id for q in batch]
        payloads = [q.model_dump() for q in batch]

        QdrantStorage(collection=QUESTIONS_COLLECTION).upsert(
            ids,
            vectors,
            payloads,
        )

        return RAGUpsertResult(ingested=len(batch))

    # Step 1: load + validate the file.
    bank = await ctx.step.run(
        "load_questions",
        lambda: _load(ctx),
        output_type=RagQuestions,
    )

    logger.info(
        "Question bank loaded: total_questions=%d",
        len(bank.questions),
    )

    # Step 2..N: one step per batch.
    total = 0

    for i in range(0, len(bank.questions), BATCH_SIZE):
        batch = bank.questions[i:i + BATCH_SIZE]

        result = await ctx.step.run(
            f"embed_batch_{i}",
            lambda b=batch: _upsert(b),
            output_type=RAGUpsertResult,
        )

        total += result.ingested

        logger.info(
            "Question bank ingestion: batch_start=%d batch_size=%d total_ingested=%d",
            i,
            len(batch),
            total,
        )

    logger.info(
        "Question bank ingestion complete: total_ingested=%d",
        total,
    )

    return {"ingested": total}


# =====================================================================================
# Generate a tailored mock interview
# Trigger: rag/interview_start
# =====================================================================================

@inngest_client.create_function(
    fn_id="RAG: interview",
    trigger=inngest.TriggerEvent(event="rag/interview_start"),
)
async def rag_interview(ctx: inngest.Context):
    """Build a tailored mock interview from a resume PDF and an optional job description.

    Event data: request_id, resume_path, and optionally jd_text.

    Steps:
      1. load_resume   - read the PDF and split it into chunks.
      2. retrieve      - pick up to RESUME_QUESTION_LIMIT questions from the resume
                         and up to JD_QUESTION_LIMIT from the JD (MMR on each side,
                         no overlap between them).
      3. write_interview - gpt-4o-mini rewrites each retrieved question for the
                         candidate, returning one question per source_id.
      4. grounding check - drop any output whose source_id was not retrieved.
      5. write the result to interview_results/<request_id>.json, which the
         Streamlit app polls.
    """

    # Unique ID supplied by Streamlit for this interview request.
    request_id = ctx.event.data["request_id"]

    logger.info(
        "RAG interview started: request_id=%s",
        request_id,
    )

    def _load(ctx) -> ResumeChunks:
        resume_path = ctx.event.data["resume_path"]

        text = read_pdf_text(resume_path)
        chunks = chunk_resume(text)

        logger.info(
            "RAG interview load: resume_path=%s chunk_count=%d resume_chars=%d",
            resume_path,
            len(chunks),
            len(text),
        )

        return ResumeChunks(chunks=chunks, full_text=text)

    def _retrieve(
            chunks: list[str],
            jd_text: str | None,
    ) -> RetrievedQuestions:
        """Select questions from the bank for this resume and optional JD.

        Resume side: search top-k per resume chunk, keep each question's best
        score, shortlist 3x the chunk count, then MMR down to RESUME_QUESTION_LIMIT.
        JD side: search top-k per JD query, drop questions already chosen for the
        resume, then MMR down to JD_QUESTION_LIMIT.

        Searches request each question's stored vector so MMR does not have to
        re-embed. The vector is dropped when the hits are converted to
        RetrievedQuestions, so it never reaches the Inngest step output.
        """

        store = QdrantStorage(collection=QUESTIONS_COLLECTION)

        # -----------------------------------------------------------------
        # 1. Resume retrieval: embed each chunk, search, dedupe by id
        # -----------------------------------------------------------------

        resume_best: dict[str, dict] = {}

        resume_vectors = embed_text(chunks) if chunks else []

        logger.info(
            "Resume retrieval started: chunks=%d",
            len(resume_vectors),
        )

        for i, vec in enumerate(resume_vectors, start=1):
            hits = store.search_questions(
                vec,
                top_k=TOP_K_PER_SEARCH,
                with_vectors=True,
            )

            logger.info(
                "Resume retrieval query %d/%d: hits=%d",
                i,
                len(resume_vectors),
                len(hits),
            )

            for hit in hits:
                qid = normalize_question_id(hit.get("id"))

                if not qid:
                    continue

                if (
                        qid not in resume_best
                        or hit["score"] > resume_best[qid]["score"]
                ):
                    resume_best[qid] = {
                        **hit,
                        "id": qid,
                    }

        resume_candidates = sorted(
            resume_best.values(),
            key=lambda h: h["score"],
            reverse=True,
        )

        logger.info(
            "Resume retrieval unique candidates: %d",
            len(resume_candidates),
        )

        # Shortlist: 3 × number_of_resume_chunks
        shortlist_size = max(0, 3 * len(resume_vectors))
        resume_shortlist = resume_candidates[:shortlist_size]

        logger.info(
            "Resume shortlist size: %d (requested=%d)",
            len(resume_shortlist),
            shortlist_size,
        )

        # MMR select up to RESUME_QUESTION_LIMIT
        resume_selected = mmr_select(
            resume_shortlist,
            limit=RESUME_QUESTION_LIMIT,
            lambda_=MMR_LAMBDA,
        )

        logger.info(
            "Resume MMR selected: %d",
            len(resume_selected),
        )

        # Fallback: fill remaining slots from highest-ranked unused candidates
        fallback_added = 0

        if len(resume_selected) < RESUME_QUESTION_LIMIT:
            used_ids = {normalize_question_id(q["id"]) for q in resume_selected}

            for cand in resume_candidates:
                if len(resume_selected) >= RESUME_QUESTION_LIMIT:
                    break

                qid = normalize_question_id(cand.get("id"))
                if not qid or qid in used_ids:
                    continue

                resume_selected.append(cand)
                used_ids.add(qid)
                fallback_added += 1

        logger.info(
            "Resume fallback added: %d (final resume count=%d)",
            fallback_added,
            len(resume_selected),
        )

        resume_selected_ids = {
            normalize_question_id(q["id"]) for q in resume_selected
        }

        # -----------------------------------------------------------------
        # 2. JD retrieval: multi-query split, dedupe, exclude resume IDs,
        #    then MMR for diversity within the JD side.
        # -----------------------------------------------------------------

        jd_selected: list[dict] = []

        if jd_text:
            logger.info("JD retrieval started")

            jd_queries = split_jd_into_queries(jd_text)

            logger.info(
                "JD split into %d queries: %r",
                len(jd_queries),
                jd_queries,
            )

            jd_best: dict[str, dict] = {}

            for query in jd_queries:
                jd_vector = embed_text([query])[0]
                hits = store.search_questions(
                    jd_vector,
                    top_k=JD_PER_QUERY_TOP_K,
                    with_vectors=True,
                )

                logger.info(
                    "JD query %r: hits=%d",
                    query,
                    len(hits),
                )

                for hit in hits:
                    qid = normalize_question_id(hit.get("id"))

                    if not qid:
                        continue

                    if (
                            qid not in jd_best
                            or hit["score"] > jd_best[qid]["score"]
                    ):
                        jd_best[qid] = {
                            **hit,
                            "id": qid,
                        }

            jd_candidates = sorted(
                jd_best.values(),
                key=lambda h: h["score"],
                reverse=True,
            )

            logger.info(
                "JD unique candidates retrieved (multi-query): %d",
                len(jd_candidates),
            )

            # Exclude IDs already selected for resume
            jd_filtered = [
                c for c in jd_candidates
                if normalize_question_id(c["id"]) not in resume_selected_ids
            ]

            excluded = len(jd_candidates) - len(jd_filtered)

            logger.info(
                "JD candidates excluded due to resume overlap: %d",
                excluded,
            )

            # MMR for diversity within the JD side.
            jd_selected = mmr_select(
                jd_filtered,
                limit=JD_QUESTION_LIMIT,
                lambda_=MMR_LAMBDA,
            )

            logger.info(
                "JD questions selected (after MMR): %d",
                len(jd_selected),
            )

            if len(jd_selected) < JD_QUESTION_LIMIT:
                logger.warning(
                    "JD retrieval shortage: selected=%d target=%d",
                    len(jd_selected),
                    JD_QUESTION_LIMIT,
                )

        else:
            logger.info(
                "JD retrieval skipped: no job description provided"
            )

        # -----------------------------------------------------------------
        # 3. Final combine + dedupe by ID (defensive safeguard)
        # -----------------------------------------------------------------

        selected: list[dict] = []
        selected_ids: set[str] = set()

        for q in resume_selected + jd_selected:
            qid = normalize_question_id(q.get("id"))
            if not qid or qid in selected_ids:
                continue
            selected.append(q)
            selected_ids.add(qid)

        logger.info(
            (
                "RAG retrieval merged: "
                "resume_selected=%d jd_selected=%d final_selected=%d"
            ),
            len(resume_selected),
            len(jd_selected),
            len(selected),
        )

        if len(selected) < FINAL_QUESTIONS:
            logger.warning(
                "Retrieval shortage: final_selected=%d target=%d "
                "(resume_available=%d jd_available=%d)",
                len(selected),
                FINAL_QUESTIONS,
                len(resume_candidates),
                len(jd_selected),
            )

        return RetrievedQuestions(questions=selected)

    # -------------------------------------------------------------------------
    # Step 1: Load resume
    # -------------------------------------------------------------------------

    resume = await ctx.step.run(
        "load_resume",
        lambda: _load(ctx),
        output_type=ResumeChunks,
    )

    logger.info(
        "RAG resume loaded: chunks=%d",
        len(resume.chunks),
    )

    # -------------------------------------------------------------------------
    # Step 2: Normalize job description
    # -------------------------------------------------------------------------

    jd_text = (ctx.event.data.get("jd_text") or "").strip()

    logger.info(
        "RAG job description: provided=%s characters=%d",
        bool(jd_text),
        len(jd_text),
    )

    # -------------------------------------------------------------------------
    # Step 3: Retrieve relevant question-bank questions
    # Inngest memoizes steps by name, so the name is bumped (retrieve_v4) when
    # the retrieval logic changes, to avoid replaying older saved output.
    # -------------------------------------------------------------------------

    found = await ctx.step.run(
        "retrieve_v4",
        lambda: _retrieve(resume.chunks, jd_text or None),
        output_type=RetrievedQuestions,
    )

    logger.info(
        "RAG prompt bank: questions_passed_to_gpt=%d",
        len(found.questions),
    )

    # -------------------------------------------------------------------------
    # Step 4: Build prompt
    # -------------------------------------------------------------------------

    bank_block = "\n".join(
        f"[{q.id}] {q.question}"
        for q in found.questions
    )

    if jd_text:
        job_description_block = (
            "JOB DESCRIPTION:\n"
            f"{jd_text}\n\n"
        )
    else:
        job_description_block = (
            "JOB DESCRIPTION:\n"
            "No job description was provided. "
            "Use the candidate's resume and the question bank to determine relevance.\n\n"
        )

    expected_count = len(found.questions)

    user_content = (
        f"Generate exactly {expected_count} interview questions.\n\n"

        "STRICT REQUIREMENTS:\n"
        "1. Generate exactly ONE tailored question for EVERY question in the question bank.\n"
        "2. Do NOT select, rank, filter, or omit any bank questions.\n"
        "3. Do NOT stop after generating 10 questions.\n"
        "4. Every bank question must produce exactly one output question.\n"
        "5. Preserve every original source_id exactly as provided.\n"
        "6. Each source_id must appear exactly once.\n"
        "7. Keep each generated question to one or two sentences and under 40 words.\n"
        "8. Tailor questions using the resume and job description where relevant.\n"
        "9. Do not invent experience or claim the candidate has used technologies "
        "not mentioned in their resume.\n\n"

        f"{job_description_block}"
        "CANDIDATE RESUME:\n"
        f"{resume.full_text}\n\n"
        "QUESTION BANK (id in brackets):\n"
        f"{bank_block}\n\n"

        "Return valid JSON only, using exactly this structure:\n"
        '{"questions": [{"source_id": "<id>", "question": "<tailored question>"}]}'
    )

    logger.info(
        "RAG prompt built: bank_questions=%d expected_outputs=%d resume_chars=%d jd_chars=%d",
        len(found.questions),
        expected_count,
        len(resume.full_text),
        len(jd_text),
    )

    # -------------------------------------------------------------------------
    # Step 5: Generate tailored interview questions
    # -------------------------------------------------------------------------

    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini",
    )

    response = await ctx.step.ai.infer(
        "write_interview",
        adapter=adapter,
        body={
            "max_tokens": 16000,
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "QUESTION GENERATION: "
                        "You must generate exactly one interview question for every "
                        "question-bank entry supplied by the user. "
                        "Never omit, filter, rank, or select only a subset of the entries. "
                        "Never stop early. Every source ID must appear exactly once. "

                        "QUESTION DIVERSITY AND QUALITY: "
                        "Keep each question meaningfully distinct. "
                        "Avoid repetitive questions that assess the same underlying concept. "
                        "Preserve the intent of each original question while tailoring its wording. "

                        "TECHNICAL ACCURACY: "
                        "Ensure that every question is technically accurate and conceptually coherent. "
                        "Do not combine technologies, languages, or concepts that have fundamentally "
                        "different implementations or meanings just to create a personalized question. "
                        "For example, do not treat Java references as equivalent to C pointers. "
                        "Never attribute experience with a technology, architecture, scale of application, "
                        "or engineering practice to the candidate unless explicitly supported by the resume. "
                        "When asking about an unfamiliar technology, frame it as a knowledge or hypothetical "
                        "question rather than claiming the candidate has experience with it. "

                        "PERSONALIZATION: "
                        "Personalization is optional, not mandatory. "
                        "A technically accurate and relevant question without a resume connection is better "
                        "than a personalized question based on an inaccurate assumption. "
                        "Do not insert project names, technologies, or implementation details into a question "
                        "unless the connection is supported by the resume and makes technical sense. "
                    ),
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        },
    )

    # -------------------------------------------------------------------------
    # Step 6: Parse GPT response
    # -------------------------------------------------------------------------

    content = response["choices"][0]["message"]["content"]

    interview = Interview.model_validate(
        json.loads(content)
    )

    generated_count = len(interview.questions)

    logger.info(
        "RAG generation: gpt_questions=%d",
        generated_count,
    )

    logger.info(
        "RAG generation validation: expected=%d generated=%d",
        expected_count,
        generated_count,
    )

    if generated_count != expected_count:
        logger.warning(
            "GPT returned an unexpected number of questions: expected=%d generated=%d",
            expected_count,
            generated_count,
        )

    # -------------------------------------------------------------------------
    # Step 7: Grounding check
    # Drop anything not based on a retrieved question.
    # -------------------------------------------------------------------------

    retrieved_ids = {
        normalize_question_id(q.id)
        for q in found.questions
    }

    grounded = [
        q for q in interview.questions
        if normalize_question_id(q.source_id) in retrieved_ids
    ]

    logger.info(
        "RAG grounding: retrieved_ids=%d generated=%d grounded=%d dropped=%d",
        len(retrieved_ids),
        len(interview.questions),
        len(grounded),
        len(interview.questions) - len(grounded),
        )

    # -------------------------------------------------------------------------
    # Step 8: Build final result
    # -------------------------------------------------------------------------

    result = {
        "questions": [
            q.model_dump()
            for q in grounded
        ],
        "dropped": len(interview.questions) - len(grounded),
    }

    # -------------------------------------------------------------------------
    # Step 9: Save result for Streamlit
    # -------------------------------------------------------------------------

    result_path = RESULTS_DIR / f"{request_id}.json"
    temp_path = RESULTS_DIR / f"{request_id}.tmp"

    temp_path.write_text(
        json.dumps(result, ensure_ascii=False),
        encoding="utf-8",
    )

    # Atomic replacement prevents Streamlit from reading a partially written file.
    temp_path.replace(result_path)

    logger.info(
        "RAG interview result saved: request_id=%s questions=%d path=%s",
        request_id,
        len(grounded),
        result_path,
    )

    return result


# =====================================================================================
# FastAPI + Inngest registration
# =====================================================================================

app = FastAPI()

# Every function must be listed here or Inngest won't see it.
inngest.fast_api.serve(
    app,
    inngest_client,
    [rag_ingest_questions, rag_interview],
)