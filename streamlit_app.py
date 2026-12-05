
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import inngest
import streamlit as st
from dotenv import load_dotenv
from vector_db import QdrantStorage

load_dotenv()

st.set_page_config(
    page_title="MockPal AI",
    page_icon="🎤",
    layout="centered"
)


# =====================================================================================
# Inngest helpers
# =====================================================================================

@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(
        app_id="rag_mock_interviewer",
        is_production=False
    )


def get_event_loop() -> asyncio.AbstractEventLoop:
    if "event_loop" not in st.session_state:
        st.session_state.event_loop = asyncio.new_event_loop()

    return st.session_state.event_loop


def run_async(coro):
    loop = get_event_loop()
    return loop.run_until_complete(coro)


# =====================================================================================
# File helpers
# =====================================================================================

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)

    file_path = uploads_dir / file.name
    file_path.write_bytes(file.getbuffer())

    return file_path


def wait_for_interview_result(
        request_id: str,
        timeout_s: float = 600.0,
        poll_interval_s: float = 1.0
) -> dict:
    results_dir = Path(__file__).resolve().parent / "interview_results"
    result_path = results_dir / f"{request_id}.json"

    start = time.time()

    while time.time() - start < timeout_s:
        if result_path.exists():
            try:
                with result_path.open("r", encoding="utf-8") as f:
                    output = json.load(f)

                if not isinstance(output, dict):
                    raise RuntimeError(
                        "Interview result file does not contain a valid JSON object."
                    )

                return output

            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Interview result file contains invalid JSON: {result_path}"
                ) from exc

        time.sleep(poll_interval_s)

    raise TimeoutError(
        f"Interview result was not saved within {timeout_s} seconds. "
        f"Request ID: {request_id}"
    )


# =====================================================================================
# Question bank helper
# =====================================================================================

def get_question_bank_count() -> int | None:
    try:
        store = QdrantStorage(collection="questions")
        result = store.client.count(
            collection_name=store.collection,
            exact=False
        )

        return int(result.count)

    except Exception as exc:
        print(f"Question bank check failed: {exc}")
        return None


# =====================================================================================
# Send interview event
# =====================================================================================

async def send_interview_start_event(
        resume_path: Path,
        jd_text: str,
        request_id: str
) -> str:
    client = get_inngest_client()

    result = await client.send(
        inngest.Event(
            name="rag/interview_start",
            data={
                "resume_path": str(resume_path.resolve()),
                "jd_text": jd_text,
                "request_id": request_id,
            },
        )
    )

    return result[0]


# =====================================================================================
# Streamlit page
# =====================================================================================

st.title("MockPal AI")

st.caption(
    "Upload your resume and paste a job description "
    "to get a tailored mock interview."
)


with st.form("interview_form"):
    resume = st.file_uploader(
        "Upload your resume",
        accept_multiple_files=False,
        type="pdf"
    )

    jd_text = st.text_area(
        "Paste your job description",
        height=200
    )

    submitted = st.form_submit_button("Start interview")


if submitted:

    if not resume or not jd_text.strip():
        st.error("Please upload a resume and paste a job description.")
        st.stop()

    with st.spinner("Checking question bank..."):
        question_count = get_question_bank_count()

    if question_count is None:
        st.error(
            "Couldn't verify question bank status. "
            "Make sure Qdrant is running, then try again."
        )
        st.stop()

    if question_count == 0:
        st.warning(
            "Question bank is empty. "
            "Please populate it before starting an interview."
        )
        st.stop()

    # Save uploaded resume
    path = save_uploaded_pdf(resume)

    # Generate a unique ID for this interview request
    request_id = str(uuid.uuid4())

    try:
        with st.spinner("Starting interview generation..."):
            event_id = run_async(
                send_interview_start_event(
                    path,
                    jd_text.strip(),
                    request_id
                )
            )

        print(f"Interview event ID: {event_id}")
        print(f"Interview request ID: {request_id}")

        with st.spinner("Writing your interview..."):
            output = wait_for_interview_result(request_id)

        questions = output.get("questions", [])

        if not questions:
            st.warning("The interview completed, but no questions were returned.")

        else:
            st.subheader("Your interview")

            for i, q in enumerate(questions, start=1):
                st.markdown(f"**{i}.** {q['question']}")

            print(f"Successfully displayed {len(questions)} questions.")

    except TimeoutError as exc:
        st.error(str(exc))

    except Exception as exc:
        st.error(f"An error occurred while generating your interview: {exc}")
        print(f"Interview error: {exc}")
