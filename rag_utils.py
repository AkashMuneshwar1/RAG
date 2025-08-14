import fitz  # PyMuPDF
import numpy as np
import faiss
import hashlib
import pickle
import os
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# 1. Read and preprocess PDF

def extract_text_from_pdf(pdf_file):

    pdf_bytes = pdf_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def chunk_text(text, chunk_size=150, chunk_overlap=20):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - chunk_overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks


def deduplicate_chunks(chunks):
    unique = []
    seen = set()
    for chunk in chunks:
        if chunk not in seen:
            unique.append(chunk)
            seen.add(chunk)
    return unique

# 2. Embedding
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def embed_chunks(chunks):
    return embedder.encode(chunks, show_progress_bar=True,batch_size=32)

# 3. FAISS Index

def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

# 4. Hashing

def compute_pdf_hash(pdf_bytes):
    return hashlib.md5(pdf_bytes).hexdigest()

# 5. Cache System

def save_to_cache(pdf_hash, chunks, embeddings, faiss_index):
    with open(f"cache/{pdf_hash}_chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open(f"cache/{pdf_hash}_embeddings.npy", "wb") as f:
        np.save(f, embeddings)
    faiss.write_index(faiss_index, f"cache/{pdf_hash}_index.faiss")


def load_from_cache(pdf_hash):
    try:
        with open(f"cache/{pdf_hash}_chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        with open(f"cache/{pdf_hash}_embeddings.npy", "rb") as f:
            embeddings = np.load(f)
        index = faiss.read_index(f"cache/{pdf_hash}_index.faiss")
        return chunks, embeddings, index
    except FileNotFoundError:
        return None, None, None

# 6. Retrieval

def retrieve_top_k(query, chunks, embeddings_index, k=3):
    query_embedding = embedder.encode([query])
    distances, indices = embeddings_index.search(np.array(query_embedding), k)
    return [chunks[i] for i in indices[0]]

# 7. LLM Generator
generator = pipeline("text2text-generation", model="google/flan-t5-small")

'''def generate_answer(context, question):
    prompt = f"You are a helpful assistant. Use ONLY the following context to answer the question.\\n\\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer clearly and concisely:"
    output = generator(prompt, max_length=256, do_sample=False)[0]['generated_text']
    return output'''
def generate_answer(context, question):
    # Truncate context if too long
    max_context_len = 2000  # adjust as needed
    context = context[:max_context_len]
    
    prompt = f"You are a helpful assistant. Use ONLY the following context to answer the question.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer clearly and concisely:"
    
    output = generator(prompt, max_new_tokens=256, do_sample=False)[0]['generated_text']
    return output


from datetime import datetime
import pandas as pd

# 8. Hallucination Detection (NLI)
nli_model = pipeline("text-classification", model="microsoft/deberta-large-mnli", return_all_scores=True)


def detect_hallucination_nli(answer, context_chunks):
    hallucinated = False
    entailment_scores = []

    for chunk in context_chunks:
        prediction = nli_model(f"{chunk} [SEP] {answer}")
        for label_score in prediction[0]:
            if label_score['label'] == 'ENTAILMENT':
                entailment_scores.append(label_score['score'])

    avg_score = sum(entailment_scores) / len(entailment_scores) if entailment_scores else 0
    if avg_score < 0.5:  # threshold can be tuned
        hallucinated = True

    return hallucinated, avg_score

# 9. Logging
def log_result(question, answer, context, halluc_status, log_file="hallucination_logs.csv"):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "context": " || ".join(context),
        "hallucination_status": halluc_status
    }
    try:
        df = pd.read_csv(log_file)
        df = pd.concat([df, pd.DataFrame([log_entry])], ignore_index=True)
    except FileNotFoundError:
        df = pd.DataFrame([log_entry])
    df.to_csv(log_file, index=False)
