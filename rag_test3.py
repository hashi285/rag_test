import ipaddress
import os
import re
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st
import tiktoken
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langserve import RemoteRunnable


def token_length(text):
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def read_uploads(uploaded_files):
    documents = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for uploaded in uploaded_files:
            suffix = Path(uploaded.name).suffix.lower()
            safe_name = f"{uuid.uuid4().hex}{suffix}"
            file_path = Path(temp_dir) / safe_name
            file_path.write_bytes(uploaded.getvalue())
            if suffix == ".pdf":
                documents.extend(PyPDFLoader(str(file_path)).load())
            elif suffix == ".docx":
                documents.extend(Docx2txtLoader(str(file_path)).load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=100, length_function=token_length
    )
    return splitter.split_documents(documents)


@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_service_url():
    value = os.environ.get("LANGSERVE_URL", "").strip()
    if not value:
        try:
            value = str(st.secrets.get("LANGSERVE_URL", "")).strip()
        except Exception:
            value = ""
    parts = urlsplit(value)
    valid = bool(parts.scheme == "https" and parts.hostname and parts.path.rstrip("/") == "/llm")
    if valid:
        try:
            ipaddress.ip_address(parts.hostname)
            valid = False
        except ValueError:
            valid = parts.hostname != "localhost" and not parts.hostname.endswith(".invalid")
    return value if valid else ""



def build_chat_chain(llm, get_history, retriever):

    router_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            사용자의 질문을 다음 두 유형으로 분류하세요.

            PERSONAL:
            문수혁의 개인 정보, 학교, 가족, 학력,
            취향 또는 등록된 문서에 관한 질문.
            관련된 후속 질문도 포함합니다.

            GENERAL:
            일반 지식, 인사, 프로그래밍,
            수학, 과학 및 일상적인 질문.

            두 유형이 함께 포함되거나 판단이 어려우면
            PERSONAL로 분류하세요.

            반드시 PERSONAL 또는 GENERAL만 출력하세요.
            """
        ),
