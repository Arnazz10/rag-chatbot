import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚", layout="wide")
st.title("AI Knowledge Assistant")
st.caption("Upload PDFs, ask questions, and get answers grounded only in the indexed documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file and st.button("Index Document", use_container_width=True):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        with st.spinner("Uploading and indexing document..."):
            response = requests.post(f"{API_BASE_URL}/upload", files=files, timeout=120)
        if response.ok:
            st.success(response.json()["message"])
        else:
            st.error(response.text)

    st.divider()
    st.write("Backend URL")
    st.code(API_BASE_URL)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("snippets"):
            st.caption("Sources")
            for snippet in message["snippets"]:
                st.write(f"- {snippet}")

question = st.chat_input("Ask a question about your uploaded documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            response = requests.post(f"{API_BASE_URL}/ask", json={"question": question}, timeout=120)

        if response.ok:
            payload = response.json()
            st.markdown(payload["answer"])
            if payload.get("snippets"):
                st.caption("Sources")
                for snippet in payload["snippets"]:
                    st.write(f"- {snippet}")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": payload["answer"],
                    "snippets": payload.get("snippets", []),
                }
            )
        else:
            error_message = response.text
            st.error(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
