
import streamlit as st
import tempfile
import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_community.vectorstores import InMemoryVectorStore


# -----------------------------
# 1. Page Configuration
# -----------------------------

load_dotenv()


st.set_page_config(
    page_title="Document Q&A Bot",
    page_icon="📚",
    layout="wide"
)


# -----------------------------
# 2. Custom Styling
# -----------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}

.block-container {
    padding-top: 2rem;
}

.stChatMessage {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# 3. Session State
# -----------------------------

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_name" not in st.session_state:
    st.session_state.file_name = None


# -----------------------------
# 4. Initialize Models
# -----------------------------

@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview"
    )


@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )


# -----------------------------
# 5. PDF Processing
# -----------------------------

def process_pdf(uploaded_file):

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        if not docs:
            raise ValueError("No readable pages found.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError("No readable text found.")

        embeddings = get_embeddings()

        vector_db = InMemoryVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        return vector_db

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# -----------------------------
# 6. Answer Generation
# -----------------------------

def generate_answer(user_query):

    vector_db = st.session_state.vector_db

    # Retrieve relevant document chunks
    documents = vector_db.similarity_search(
        query=user_query,
        k=3
    )

    if not documents:
        return "No relevant information found.", []

    # Build context with page numbers
    context_parts = []
    sources = []

    for doc in documents:

        page_number = int(doc.metadata.get("page", 0)) + 1

        source_name = st.session_state.file_name

        context_parts.append(
            f"""
            SOURCE: {source_name}
            PAGE: {page_number}

            CONTENT:
            {doc.page_content}
            """
        )

        sources.append({
            "file": source_name,
            "page": page_number,
            "content": doc.page_content
        })

    context = "\n\n".join(context_parts)

    # Prompt
    prompt = f"""
    You are a professional Document Q&A assistant.

    Answer the question using ONLY the provided document context.

    Instructions:
    1. Give accurate and clear answers.
    2. Do not invent information.
    3. If information is unavailable, say so.
    4. Mention relevant page numbers in your answer
       using citations such as [Page 2].
    5. Do not cite pages that do not support your answer.

    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {user_query}

    ANSWER:
    """

    # Generate response
    llm = get_llm()

    response = llm.invoke(prompt)

    if isinstance(response.content, list):

        answer = "\n".join(
            item.get("text", "")
            for item in response.content
            if item.get("type") == "text"
        )

    else:
        answer = str(response.content)

    return answer, sources


# -----------------------------
# 7. Display Message
# -----------------------------

def display_message(message):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display sources for assistant messages
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Sources and Page References"):

                    for index, source in enumerate(sources, 1):

                        st.markdown(
                            f"**Source {index}: {source['file']}**"
                        )

                        st.info(
                            f"📄 Page {source['page']}"
                        )

                        st.caption(
                            source["content"]
                        )

                        st.divider()


# -----------------------------
# 8. Sidebar
# -----------------------------

with st.sidebar:

    st.title("📚 Document Q&A")

    st.write("Upload a PDF to start chatting.")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if st.button(
        "Process Document",
        use_container_width=True
    ):

        if uploaded_file is None:

            st.warning("Please upload a PDF first.")

        else:

            with st.spinner("Processing your PDF..."):

                try:

                    vector_db = process_pdf(uploaded_file)

                    st.session_state.vector_db = vector_db

                    st.session_state.file_name = uploaded_file.name

                    st.session_state.messages = []

                    st.success("PDF processed successfully!")

                    st.rerun()

                except Exception as e:

                    st.error(f"Processing failed: {e}")

    if st.session_state.file_name:

        st.divider()

        st.success("Document Ready")

        st.write(
            f"📄 {st.session_state.file_name}"
        )

        if st.button(
            "Clear Chat",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.rerun()


# -----------------------------
# 9. Main Chat Interface
# -----------------------------

st.title("💬 Document Q&A Chatbot")

st.caption(
    "Ask questions about your PDF using Gemini AI and RAG."
)


if st.session_state.vector_db is None:

    st.info(
        "👈 Upload a PDF and click Process Document to begin."
    )

    st.markdown("""
    ### Features

    - 📄 PDF document upload
    - 🔍 Semantic document search
    - 🤖 Gemini AI-powered answers
    - 💬 Interactive chat history
    - 📚 Source citations and page references
    """)

else:

    st.success(
        f"Currently chatting with: {st.session_state.file_name}"
    )

    # Display chat history
    for message in st.session_state.messages:

        display_message(message)

    # User input
    user_query = st.chat_input(
        "Ask anything about your PDF..."
    )

    if user_query:

        user_message = {
            "role": "user",
            "content": user_query
        }

        st.session_state.messages.append(user_message)

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching document and generating answer..."
            ):

                try:

                    answer, sources = generate_answer(user_query)

                    st.markdown(answer)

                    if sources:

                        with st.expander(
                            "📚 View Sources and Page References"
                        ):

                            for index, source in enumerate(sources, 1):

                                st.markdown(
                                    f"**Source {index}: {source['file']}**"
                                )

                                st.info(
                                    f"📄 Page {source['page']}"
                                )

                                st.caption(
                                    source["content"]
                                )

                                st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    error_message = f"Something went wrong: {e}"

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })
