import asyncio
from pathlib import Path
import time
import os
import requests
import streamlit as st
import inngest
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")

def save_uploaded_pdf(file) -> Path:
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    file_path = uploads_dir / file.name
    file_bytes = file.getbuffer()
    file_path.write_bytes(file_bytes)
    return file_path

def send_rag_ingest_event(pdf_path: str):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        client = inngest.Inngest(app_id="rag_app", is_production=False)
        response = loop.run_until_complete(
            client.send(
                inngest.Event(
                    name="rag/ingest_pdf",
                    data={
                        "pdf_path": str(pdf_path),
                        "source_id": "uploaded_resume"
                    }
                )
            )
        )
        return response
    finally:
        loop.close()

st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    with st.spinner("Uploading and triggering ingestion..."):
        path = save_uploaded_pdf(uploaded)
        send_rag_ingest_event(str(path))
        time.sleep(0.3)
    st.success(f"Triggered ingestion for: {path.name}")
    st.caption("You can upload another PDF if you like.")

st.divider()
st.title("Ask a question about your PDFs")

def send_rag_query_event(question: str, top_k: int) -> str:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        client = inngest.Inngest(app_id="rag_app", is_production=False)
        result = loop.run_until_complete(
            client.send(
                inngest.Event(
                    name="rag/query_pdf_ai",
                    data={
                        "question": question,
                        "top_k": top_k,
                    },
                )
            )
        )
        return result[0]
    finally:
        loop.close()

def _inngest_api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")

def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    resp = requests.get(url)
    resp.raise_for_status()
    data = resp.json()
    return data.get("data", [])

def wait_for_run_output(event_id, timeout=300):
    start_time = time.time()
    last_status = "Running"
    
    while time.time() - start_time < timeout:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            if status == "Completed":
                return run.get("output", {})
            if status in ["Failed", "Cancelled"]:
                raise RuntimeError(f"Run stopped with status: {status}")
            last_status = status
            
        time.sleep(5)
        
    raise TimeoutError(f"Timed out waiting for run output (last status: {last_status})")

with st.form("rag_query_form"):
    question = st.text_input("Your question")
    top_k = st.number_input("How many chunks to retrieve", min_value=1, max_value=20, value=5, step=1)
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        with st.spinner("Sending event and generating answer..."):
            event_id = send_rag_query_event(question.strip(), int(top_k))
            output = wait_for_run_output(event_id)
            answer = output.get("answer", "")
            sources = output.get("sources", [])

        st.subheader("Answer")
        st.write(answer or "(No answer)")
        if sources:
            st.caption("Sources")
            for s in sources:
                st.write(f"- {s}")