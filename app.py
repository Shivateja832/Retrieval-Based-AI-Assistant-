import os

from chromadb.errors import ChromaError
from openai import OpenAIError
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from rag_assistant.assistant import MaintenanceAssistant
from rag_assistant.config import settings
from rag_assistant.openai_client import OpenAIClient
from rag_assistant.vector_store import MaintenanceVectorStore

st.set_page_config(page_title="Maintenance RAG Assistant", page_icon="🔧", layout="wide")
st.title("Maintenance RAG Assistant")
st.caption("Evidence-grounded maintenance answers, powered by OpenAI and your document knowledge base.")


def get_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        return api_key
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, StreamlitSecretNotFoundError) as error:
        raise RuntimeError(
            "Set OPENAI_API_KEY in your local .env file or in Streamlit Cloud app secrets."
        ) from error
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError("OPENAI_API_KEY is empty. Add a valid key to your app secrets.")
    return api_key.strip()


@st.cache_resource
def load_components():
    openai_client = OpenAIClient(
        api_key=get_openai_api_key(),
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        timeout=settings.request_timeout,
    )
    store = MaintenanceVectorStore(
        persist_directory=settings.chroma_dir,
        embedding_client=openai_client,
        chunk_words=settings.chunk_words,
        chunk_overlap=settings.chunk_overlap,
    )
    assistant = MaintenanceAssistant(
        vector_store=store,
        llm_client=openai_client,
        top_k=settings.top_k,
        max_cosine_distance=settings.max_cosine_distance,
    )
    return store, assistant


try:
    store, assistant = load_components()
    if "index_ready" not in st.session_state:
        with st.spinner("Indexing the maintenance documents..."):
            chunk_count = store.sync_documents(settings.documents_dir)
        st.session_state["index_ready"] = True
        st.success(f"Knowledge base ready: {chunk_count} chunks indexed.")
except (ChromaError, OpenAIError, OSError, RuntimeError, ValueError) as error:
    st.error(f"Could not initialize the assistant. Check your API key and OpenAI model configuration. Details: {error}")
    st.stop()

with st.sidebar:
    st.subheader("Knowledge base")
    st.write(f"Documents: `{settings.documents_dir.name}/`")
    st.write(f"Chat model: `{settings.chat_model}`")
    st.write(f"Embedding model: `{settings.embedding_model}`")
    if st.button("Refresh document index"):
        try:
            with st.spinner("Refreshing indexed documents..."):
                count = store.sync_documents(settings.documents_dir)
            st.success(f"Index refreshed: {count} chunks.")
        except (ChromaError, OpenAIError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Index refresh failed: {error}")

question = st.text_area(
    "Ask a maintenance question",
    placeholder="Example: What should I check if my air conditioner is not cooling?",
)
if st.button("Get answer", type="primary"):
    if not question.strip():
        st.warning("Enter a maintenance question.")
    else:
        try:
            with st.spinner("Searching the knowledge base and preparing an answer..."):
                result = assistant.answer(question)
            st.subheader("Answer")
            st.write(result.answer)
            st.subheader("Retrieved chunks used")
            if result.sources:
                for source in result.sources:
                    with st.expander(
                        f"{source['source']} — chunk {source['chunk_index']} "
                        f"(cosine distance {source['distance']:.3f})"
                    ):
                        st.write(source["text"])
            else:
                st.info("No knowledge-base chunks met the relevance threshold, so no LLM answer was generated.")
        except (ChromaError, OpenAIError, RuntimeError, ValueError) as error:
            st.error(f"Answer generation failed: {error}")
