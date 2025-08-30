# app.py
import streamlit as st
from pipeline import PDFQA

st.set_page_config(page_title="StudyMate - PDF Q&A", layout="centered")

if "qa" not in st.session_state:
    st.session_state.qa = PDFQA()

st.title("📘 StudyMate — PDF Q&A (local, no API keys)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file is not None:
    st.session_state.qa.process_pdf(uploaded_file)
    st.success("✅ PDF processed. Ask a question now.")

question = st.text_input("Ask a question about the uploaded PDF:")

if st.button("Get Answer"):
    if not uploaded_file:
        st.warning("Please upload a PDF first.")
    elif not question.strip():
        st.warning("Please type a question.")
    else:
        with st.spinner("Searching and extracting answer..."):
            ans = st.session_state.qa.answer_question(question, top_k=5)
        st.subheader("Answer")
        st.write(ans)
