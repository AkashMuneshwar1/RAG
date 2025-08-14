import streamlit as st
import numpy as np
import os
from rag_utils import (
    extract_text_from_pdf,
    chunk_text,
    deduplicate_chunks,
    embed_chunks,
    build_faiss_index,
    retrieve_top_k,
    generate_answer,
    compute_pdf_hash,
    save_to_cache,
    load_from_cache,
    log_result,
    detect_hallucination_nli
)

st.title("📄 RAG PDF Q&A App with Caching")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    pdf_bytes = uploaded_file.read()
    pdf_hash = compute_pdf_hash(pdf_bytes)

    os.makedirs("cache", exist_ok=True)

    st.info("Checking cache for existing embeddings...")
    chunks, embeddings, faiss_index = load_from_cache(pdf_hash)

    if chunks is None:
        st.info("Processing and embedding PDF... This may take a moment.")
        raw_text = extract_text_from_pdf(uploaded_file)

        chunk_size = st.slider("Chunk Size", 50, 500, 150)
        chunk_overlap = st.slider("Chunk Overlap", 0, 100, 20)

        chunks = chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = deduplicate_chunks(chunks)

        embeddings = embed_chunks(chunks)
        faiss_index = build_faiss_index(np.array(embeddings))

        save_to_cache(pdf_hash, chunks, np.array(embeddings), faiss_index)
        st.success("Embeddings cached for future use!")
    else:
        st.success("Loaded from cache ✅")

    question = st.text_input("Ask a question from the document:")
    top_k = st.slider("Select Top-K chunks", 1, 5, 3)

    if question:
        top_chunks = retrieve_top_k(question, chunks, faiss_index, k=top_k)
        context = "\n".join(top_chunks)
        with st.spinner("Generating answer..."):
            answer = generate_answer(context, question)
            halluc_status = detect_hallucination_nli(answer, top_chunks)
            log_result(question, answer, top_chunks, halluc_status)

        st.subheader("🧠 Answer")
        st.markdown(f"**{answer.strip()}**")

        st.subheader("⚠️ Hallucination Detection")
        st.markdown(f"**Status:** {halluc_status}")

        with st.expander("📚 Retrieved context"):
            st.write(context)


'''import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import pickle

# Embeddings & LLM setup
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
qa_pipeline = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_length=512)
llm = HuggingFacePipeline(pipeline=qa_pipeline)

# Load documents and index if not exist
if not os.path.exists("faiss_index"):
    loader = PyPDFLoader("mc & wa.pdf")
    pages = loader.load_and_split()
    db = FAISS.from_documents(pages, embedding_model)
    db.save_local("faiss_index")
else:
    db = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)


# Retrieval chain
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

# Q&A history storage
history_file = "qa_history.pkl"
if os.path.exists(history_file):
    with open(history_file, "rb") as f:
        qa_history = pickle.load(f)
else:
    qa_history = []

# Streamlit UI
st.title("📖 RAG Q&A with FAISS + Hallucination Detection")
query = st.text_input("Ask a question:")

if query:
    # Get result
    result = qa_chain.invoke({"query": query})
    answer = result["result"]
    docs = result["source_documents"]

    # Compute similarity score (hallucination detection)
    from sentence_transformers import SentenceTransformer, util
    sim_model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = sim_model.encode(query, convert_to_tensor=True)
    source_text = " ".join([doc.page_content for doc in docs])
    source_embedding = sim_model.encode(source_text, convert_to_tensor=True)
    similarity = float(util.cos_sim(query_embedding, source_embedding))

    # Save to history
    qa_history.append({
        "question": query,
        "answer": answer,
        "similarity": similarity,
        "sources": [doc.page_content for doc in docs]
    })
    with open(history_file, "wb") as f:
        pickle.dump(qa_history, f)

    # Display result
    st.subheader("Answer:")
    st.write(answer)

    st.subheader("🔍 Hallucination Detection")
    st.write(f"Similarity score: `{similarity:.2f}`")
    if similarity < 0.5:
        st.warning("⚠️ Possible hallucination detected! The model's answer may not match the source.")

    st.subheader("📚 Source Context")
    for i, doc in enumerate(docs):
        st.markdown(f"**Chunk {i+1}:**")
        st.write(doc.page_content)

# Show history
if st.button("Show Q&A History"):
    for i, entry in enumerate(qa_history):
        st.markdown(f"**Q{i+1}:** {entry['question']}")
        st.markdown(f"**A{i+1}:** {entry['answer']}")
        st.markdown(f"**Similarity:** `{entry['similarity']:.2f}`")
        st.markdown("---")

'''