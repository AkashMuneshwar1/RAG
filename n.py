import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import pickle
from sentence_transformers import SentenceTransformer, util

# =========================
# 1️⃣ Setup Embeddings & LLM
# =========================
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

qa_pipeline = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=512
)
llm = HuggingFacePipeline(pipeline=qa_pipeline)

# =========================
# 2️⃣ Load PDF & FAISS Index
# =========================
PDF_FILE = "mc & wa.pdf"
INDEX_DIR = "faiss_index"

if not os.path.exists(INDEX_DIR):
    st.info("Building FAISS index for the first time...")
    loader = PyPDFLoader(PDF_FILE)
    pages = loader.load_and_split()
    db = FAISS.from_documents(pages, embedding_model)
    db.save_local(INDEX_DIR)
else:
    db = FAISS.load_local(INDEX_DIR, embedding_model, allow_dangerous_deserialization=True)

# Create retrieval-based QA chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever(),return_source_documents=True)

# =========================
# 3️⃣ Load or Create History
# =========================
HISTORY_FILE = "qa_history.pkl"

if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, "rb") as f:
        qa_history = pickle.load(f)
else:
    qa_history = []

# =========================
# 4️⃣ Streamlit UI
# =========================
st.title("📖 RAG Q&A with FAISS + Hallucination Detection")

query = st.text_input("Ask a question from the PDF:")

if query:
    # Run retrieval-based QA
    result = qa_chain.invoke({"query": query})
    answer = result["result"]
    docs = result["source_documents"]

    # =========================
    # 5️⃣ Hallucination Detection (Similarity Check)
    # =========================
    sim_model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = sim_model.encode(query, convert_to_tensor=True)
    source_text = " ".join([doc.page_content for doc in docs])
    source_embedding = sim_model.encode(source_text, convert_to_tensor=True)
    similarity = float(util.cos_sim(query_embedding, source_embedding))

    # Save Q&A to history
    qa_history.append({
        "question": query,
        "answer": answer,
        "similarity": similarity,
        "sources": [doc.page_content for doc in docs]
    })
    with open(HISTORY_FILE, "wb") as f:
        pickle.dump(qa_history, f)

    # =========================
    # 6️⃣ Display Results
    # =========================
    st.subheader("💡 Answer:")
    st.write(answer)

    st.subheader("🔍 Hallucination Detection")
    st.write(f"Similarity score: `{similarity:.2f}`")
    if similarity < 0.5:
        st.warning("⚠️ Possible hallucination detected! The model's answer may not fully match the source context.")

    st.subheader("📚 Source Context")
    for i, doc in enumerate(docs):
        st.markdown(f"**Chunk {i+1}:**")
        st.write(doc.page_content)

# =========================
# 7️⃣ Show History
# =========================
if st.button("📜 Show Q&A History"):
    for i, entry in enumerate(qa_history):
        st.markdown(f"**Q{i+1}:** {entry['question']}")
        st.markdown(f"**A{i+1}:** {entry['answer']}")
        st.markdown(f"**Similarity:** `{entry['similarity']:.2f}`")
        st.markdown("---")
