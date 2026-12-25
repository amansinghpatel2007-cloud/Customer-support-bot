import os
import streamlit as st
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Customer Support Bot", page_icon="💬")
st.title("💬 Customer Support Assistant")

api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY. Please add it to Streamlit Secrets.")
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key


@st.cache_resource
def setup_rag_chain():
    raw_docs = [
        Document(
            page_content=(
                "Return Policy: Customers can return any unworn item within 30"
                " days of delivery for a full refund. Return shipping is free"
                " for orders over $50."
            )
        ),
        Document(
            page_content=(
                "Shipping Times: Standard shipping takes 3-5 business days."
                " Express shipping takes 1-2 business days and costs $15."
            )
        ),
        Document(
            page_content=(
                "Support Hours: Live human agents are available Monday to Friday"
                " from 9 AM to 6 PM IST at support@example.com."
            )
        ),
    ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(raw_docs)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

    system_prompt = (
        "You are a helpful and polite customer support assistant. "
        "Answer the customer's question using ONLY the context provided below. "
        "If the answer is not in the context, say: 'I don't have that"
        " information—please email support@example.com so a human agent can"
        " assist you.' Never invent policies or prices.\n\nContext:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, qa_chain)


rag_chain = setup_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! How can I help you with orders, shipping, or returns today?",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask a question about our policies..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Checking policies..."):
            response = rag_chain.invoke({"input": user_input})
            answer = response["answer"]
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
