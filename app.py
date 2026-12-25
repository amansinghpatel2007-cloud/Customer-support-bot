import os
import streamlit as st
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Page Configuration & Branding
st.set_page_config(
    page_title="UrbanKart India | Customer Support",
    page_icon="🛍️",
    layout="centered",
)

st.title("🛍️ UrbanKart India Support")
st.caption("Ask about our 35+ tech gadgets, bundle deals, payment options, or student discounts.")

# 2. Load API Key
api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY. Please add it to Streamlit Secrets.")
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key


# 3. Build & Cache History-Aware RAG Chain
@st.cache_resource
def setup_rag_chain():
    loader = TextLoader("knowledge.txt", encoding="utf-8")
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(raw_docs)

    # Free, fast local embeddings (no API rate limits!)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

    # Step A: Rewrite follow-up questions using chat history
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question which might reference "
        "context in the chat history, formulate a standalone question which can be "
        "understood without the chat history. Do NOT answer the question, just "
        "reformulate it if needed and otherwise return it as is."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Step B: Answer strictly from retrieved knowledge.txt context
    qa_system_prompt = (
        "You are a friendly, concise customer support assistant for UrbanKart India. "
        "Answer the customer's question using ONLY the context provided below. "
        "Format product lists or comparisons cleanly with bullet points and prices in ₹. "
        "If the answer is not in the context, say: 'I don't have that information—"
        "please contact our team at support@urbankart-demo.in or WhatsApp +91-98765-43210.' "
        "Never invent products, policies, or prices.\n\nContext:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


rag_chain = setup_rag_chain()

# 4. Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! 👋 Welcome to **UrbanKart India**. How can I help you with our products, combos, or offers today?",
        }
    ]

# 5. Sidebar with Quick Prompts & Reset Button
with st.sidebar:
    st.header("🛒 Product Categories")
    st.markdown(
        "- Audio & Wearables\n"
        "- Power & Chargers\n"
        "- Workspace & Desk Setup\n"
        "- Smart Home & Lighting\n"
        "- Travel & Everyday Carry\n"
        "- Grooming & Personal Care\n"
        "- Bundle Deals & Combos"
    )
    st.divider()
    st.subheader("⚡ Quick Questions")
    quick_questions = [
        "What wireless earbuds do you have?",
        "Show me bundle deals and savings",
        "Are there any student or first-order discounts?",
        "What chargers work with laptops?",
    ]
    selected_quick = None
    for q in quick_questions:
        if st.button(q, use_container_width=True):
            selected_quick = q

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chat cleared! How can I help you today?",
            }
        ]
        st.rerun()

# 6. Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 7. Handle User Input (Typed or Quick Button)
user_input = st.chat_input("Ask about products, prices, or discounts...") or selected_quick

if user_input:
    chat_history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Checking UrbanKart catalog..."):
            response = rag_chain.invoke({
                "input": user_input,
                "chat_history": chat_history,
            })
            answer = response["answer"]
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
