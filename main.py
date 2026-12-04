import logging
import os
import json
import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI
from inngest.experimental import ai



from data_loader import embed_text, read_questions_json, read_pdf_text, chunk_resume
from vector_db import QdrantStorage
from custom_types import (
    RAGUpsertResult,
    RagQuestion,
    RagQuestions, ResumeChunks,
    RetrievedQuestions, Interview
)

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_mock_interviewer",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),  # lets steps return Pydantic models (output_type=...)
)

# How many questions to embed + upsert per Inngest step.
# Small enough to stay under OpenAI's per-request input limit, big enough to keep the step count low
# (4,055 questions / 200 = ~21 steps).
BATCH_SIZE = 200
QUESTIONS_COLLECTION = "questions"
TOP_K_PER_SEARCH = 10
FINAL_QUESTIONS = 30


def normalize_question_id(raw_id: str | None) -> str:
    if raw_id is None:
        return ""
    return str(raw_id).strip().strip("[]").strip()


# =====================================================================================
# NEW: ingest the question bank (run once, or again after you update questions.json)
# Trigger it from the Inngest dashboard (localhost:8288) with:
#   event name: rag/questions_ingest
#   data:       {"file_path": "data/mockpal-question-bank/questions.json"}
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
        # TODO: vectors  = embed_text([...the .question of each item in batch...])
        # TODO: ids      = [...the .id of each item...]
        #       (already UUIDv5 strings, so don't generate new ones like rag_ingest_pdf does;
        #        reusing them is what makes re-running this function update instead of duplicate)
        # TODO: payloads = [...each item's .model_dump()...]  (Qdrant wants plain dicts)

        vectors = embed_text([q.question for q in batch])
        ids = [q.id for q in batch]
        payloads = [q.model_dump() for q in batch]
        QdrantStorage(collection=QUESTIONS_COLLECTION).upsert(ids, vectors, payloads)
        return RAGUpsertResult(ingested=len(batch))

    # Step 1: load + validate the file (one checkpoint)
    bank = await ctx.step.run("load_questions", lambda: _load(ctx), output_type=RagQuestions)

    # Step 2..N: one step per batch, so a failure only retries that batch
    total = 0
    for i in range(0, len(bank.questions), BATCH_SIZE):
        batch = bank.questions[i : i + BATCH_SIZE]
        result = await ctx.step.run(
                  f"embed_batch_{i}",            # every step needs a UNIQUE name
                  lambda b=batch: _upsert(b),    # b=batch binds THIS batch (late-binding trap)
                  output_type=RAGUpsertResult,
              )
        total += result.ingested


    return {"ingested": total}

@inngest_client.create_function(
    fn_id="RAG: interview",
    trigger=inngest.TriggerEvent(event="rag/interview_start"),
)
async def rag_interview(ctx: inngest.Context):
    def _load(ctx) -> ResumeChunks:
        # TODO: the resume's chunks and its full text
        resume_path = ctx.event.data["resume_path"]
        text = read_pdf_text(resume_path)
        chunks = chunk_resume(text)
        logging.getLogger("uvicorn").info(
            "RAG interview load: resume_path=%s chunk_count=%d",
            resume_path,
            len(chunks),
        )
        return ResumeChunks(chunks=chunks, full_text=text)

    def _retrieve(chunks: list[str], jd_text: str) -> RetrievedQuestions:
        store = QdrantStorage(collection=QUESTIONS_COLLECTION)
        texts = chunks + [jd_text]
        vectors = embed_text(texts)
        logger = logging.getLogger("uvicorn")
        logger.info(
            "RAG retrieval start: chunk_count=%d total_queries=%d top_k_per_search=%d",
            len(chunks),
            len(vectors),
            TOP_K_PER_SEARCH,
        )

        best = {}
        for i, vec in enumerate(vectors, start=1):
            hits = store.search_questions(vec, top_k=TOP_K_PER_SEARCH)
            logger.info("RAG retrieval query %d/%d: hits=%d", i, len(vectors), len(hits))
            for hit in hits:
                qid = normalize_question_id(hit.get("id"))
                if not qid:
                    continue
                if qid not in best or hit["score"] > best[qid]["score"]:
                    best[qid] = {**hit, "id": qid}

        logger.info("RAG retrieval dedupe: unique_questions=%d", len(best))

        top = sorted(best.values(), key=lambda h: h["score"], reverse=True)[:FINAL_QUESTIONS]
        logger.info(
            "RAG retrieval final selection: selected_for_generation=%d cap=%d",
            len(top),
            FINAL_QUESTIONS,
        )
        return RetrievedQuestions(questions=top)


    resume = await ctx.step.run("load_resume", lambda: _load(ctx), output_type=ResumeChunks)
    jd_text = ctx.event.data["jd_text"]
    found = await ctx.step.run("retrieve", lambda: _retrieve(resume.chunks, jd_text),
                               output_type=RetrievedQuestions)
    logging.getLogger("uvicorn").info(
        "RAG prompt bank: questions_passed_to_gpt=%d",
        len(found.questions),
    )

    # ---- step 5: write the interview from the retrieved questions ----
    bank_block = "\n".join(f"[{q.id}] {q.question}" for q in found.questions)
    user_content = (
        "JOB DESCRIPTION:\n"
        f"{jd_text}\n\n"
        "CANDIDATE RESUME:\n"
        f"{resume.full_text}\n\n"
        "BANK QUESTIONS (id in brackets):\n"
        f"{bank_block}\n\n"
        "For each bank question, write one interview question tailored to this candidate's "
        "resume and this role. Keep each question to one or two sentences (under 40 words). "
        "Keep each id exactly as given. Return JSON only, in this shape:\n"
        '{"questions": [{"source_id": "<id>", "question": "<tailored question>"}]}'
    )

    adapter = ai.openai.Adapter(auth_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini")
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
                        "You are an experienced hiring manager running a mock interview. "
                        "Base every question on one of the provided bank questions. "
                        "Tailor it to the candidate's resume and the role, ask one clear thing at a time, "
                        "and never invent details that are not in the resume. "
                        "Where it fits, connect the question to a specific project or experience from the resume."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        },
    )

    content = response["choices"][0]["message"]["content"]
    interview = Interview.model_validate(json.loads(content))
    logger = logging.getLogger("uvicorn")
    logger.info("RAG generation: gpt_questions=%d", len(interview.questions))

    # grounding check: drop anything not based on a retrieved question
    retrieved_ids = {normalize_question_id(q.id) for q in found.questions}
    grounded = [q for q in interview.questions if normalize_question_id(q.source_id) in retrieved_ids]
    logger.info(
        "RAG grounding: retrieved_ids=%d generated=%d grounded=%d dropped=%d",
        len(retrieved_ids),
        len(interview.questions),
        len(grounded),
        len(interview.questions) - len(grounded),
    )
    return {
        "questions": [q.model_dump() for q in grounded],
        "dropped": len(interview.questions) - len(grounded),
    }

app = FastAPI()

# Every function must be listed here or Inngest won't see it.
# After editing: restart uvicorn, then check the dashboard lists "RAG: ingest questions".
inngest.fast_api.serve(app, inngest_client, [rag_ingest_questions, rag_interview])