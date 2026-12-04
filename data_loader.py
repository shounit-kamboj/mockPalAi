from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
import json

load_dotenv()

client = OpenAI()

#chunk the pdf sentences data with overlap

EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

resume_splitter = SentenceSplitter(chunk_size=120, chunk_overlap=20)

def embed_text(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]

#reads json question bank
def read_questions_json(file_path: str) -> list[dict]:
    with open(file_path, "r",encoding="utf-8") as f:
        return json.load(f)

def read_pdf_text(file_path: str) -> str:
    docs = PDFReader().load_data(file = file_path)
    texts = [doc.text for doc in docs if getattr(doc, "text", None)]
    return "\n".join(texts)

def chunk_resume(text: str) -> list[str]:
    return resume_splitter.split_text(text) #chunks in size specified in resume_splitter



