import logging
import os
import json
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
TOP_K_PER_SEARCH = 10
FINAL_QUESTIONS = 30


def normalize_question_id(raw_id: str | None) -> str:
    if raw_id is None:
        return ""
    return str(raw_id).strip().strip("[]").strip()


# =====================================================================================
# Ingest the question bank (run once, or again after updating questions.json)
# Trigger: rag/questions_ingest
# =====================================================================================

@inngest_client.create_function(
    fn_id="RAG: ingest questions",
    trigger=inngest.TriggerEvent(event="rag/questions_ingest"),
)
async def rag_ingest_questions(ctx: inngest.Context):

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

        store = QdrantStorage(collection=QUESTIONS_COLLECTION)

        # Only embed the JD if it contains actual text.
        texts = chunks.copy()

        if jd_text:
            texts.append(jd_text)

        vectors = embed_text(texts)

        logger.info(
            "RAG retrieval start: resume_chunks=%d jd_provided=%s total_queries=%d top_k_per_search=%d",
            len(chunks),
            bool(jd_text),
            len(vectors),
            TOP_K_PER_SEARCH,
        )

        best = {}

        # Search Qdrant once for each resume chunk and, if available, the JD.
        for i, vec in enumerate(vectors, start=1):
            hits = store.search_questions(
                vec,
                top_k=TOP_K_PER_SEARCH,
            )

            logger.info(
                "RAG retrieval query %d/%d: hits=%d",
                i,
                len(vectors),
                len(hits),
            )

            for hit in hits:
                qid = normalize_question_id(hit.get("id"))

                if not qid:
                    continue

                if qid not in best or hit["score"] > best[qid]["score"]:
                    best[qid] = {
                        **hit,
                        "id": qid,
                    }

        logger.info(
            "RAG retrieval dedupe: unique_questions=%d",
            len(best),
        )

        # Keep the highest-scoring unique questions.
        top = sorted(
            best.values(),
            key=lambda h: h["score"],
            reverse=True,
        )[:FINAL_QUESTIONS]

        logger.info(
            "RAG retrieval final selection: selected_for_generation=%d cap=%d",
            len(top),
            FINAL_QUESTIONS,
        )

        return RetrievedQuestions(questions=top)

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
    # -------------------------------------------------------------------------

    found = await ctx.step.run(
        "retrieve",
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

    user_content = (
        f"{job_description_block}"
        "CANDIDATE RESUME:\n"
        f"{resume.full_text}\n\n"
        "BANK QUESTIONS (id in brackets):\n"
        f"{bank_block}\n\n"
        "For each bank question, write one interview question tailored to this candidate's "
        "resume and this role. Keep each question to one or two sentences (under 40 words). "
        "Keep each id exactly as given. Return JSON only, in this shape:\n"
        '{"questions": [{"source_id": "<id>", "question": "<tailored question>"}]}'
    )

    logger.info(
        "RAG prompt built: bank_questions=%d resume_chars=%d jd_chars=%d",
        len(found.questions),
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
                        "QUESTION DIVERSITY AND QUALITY: "
                        "Select questions from a broad range of relevant question-bank entries. "
                        "Do not repeatedly select questions that assess the same underlying concept. "
                        "Each question must assess a meaningfully different skill, concept, or area of knowledge. "
                        "Do not generate multiple variations of the same question simply to reach the required question count. "
                        "Use a source question ID only once unless there are genuinely distinct ways to assess its underlying concept. "
                        "Prioritize coverage across different relevant technical areas rather than generating many questions about one topic. "

                        "TECHNICAL ACCURACY: "
                        "Ensure that every question is technically accurate and conceptually coherent. "
                        "Do not combine technologies, languages, or concepts that have fundamentally different implementations or meanings just to create a personalized question. "
                        "For example, do not treat Java references as equivalent to C pointers. "
                        "Never attribute experience with a technology, architecture, scale of application, or engineering practice to the candidate unless explicitly supported by the resume. "
                        "When asking about an unfamiliar technology, frame it as a knowledge or hypothetical question rather than claiming the candidate has experience with it. "

                        "PERSONALIZATION: "
                        "Personalization is optional, not mandatory. "
                        "A technically accurate and relevant question without a resume connection is better than a personalized question based on an inaccurate assumption. "
                        "Do not insert project names, technologies, or implementation details into a question unless the connection is supported by the resume and makes technical sense. "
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

    logger.info(
        "RAG generation: gpt_questions=%d",
        len(interview.questions),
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