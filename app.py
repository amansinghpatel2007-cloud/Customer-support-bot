import csv
import os
import re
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
st.caption("Ask about our products, discounts, or track your order using your Order ID (e.g., ORD101).")

# 2. Load API Key
api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY. Please add it to Streamlit Secrets.")
    st.stop()
os.environ["GEMINI_API_KEY"] = api_key


# 3. Helper Function: Look up exact Order ID in orders.csv
def lookup_order(order_id: str):
    if not os.path.exists("orders.csv"):
        return None
    with open("orders.csv", mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["order_id"].strip().upper() == order_id.upper():
                return row
    return None


# 4. Build & Cache History-Aware RAG Chain for Product Knowledge
@st.cache_resource
def setup_rag_chain():
    loader = TextLoader("knowledge.txt", encoding="utf-8")
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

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

    qa_system_prompt = (
        "You are a friendly, concise customer support assistant for UrbanKart India. "
        "Answer the customer's question using ONLY the context provided below. "
        "If the customer asks where their order is without giving an Order ID, "
        "politely ask them to share their Order ID (for example: ORD101). "
        "Format product lists cleanly with bullet points and prices in ₹. "
        "If the answer is not in the context, say: 'I don't have that information—"
        "please contact our team at support@urbankart-demo.in or WhatsApp +91-98765-43210.' "
        "Never invent products, orders, policies, or prices.\n\nContext:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


rag_chain = setup_rag_chain()

# 5. Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! 👋 Welcome to **UrbanKart India**. Ask me about our products, offers, or share your **Order ID** (like `ORD101`) to track your delivery!",
        }
    ]

# 6. Sidebar with Quick Prompts & Sample Order IDs
with st.sidebar:
    st.header("📦 Track Sample Orders")
    st.caption("Try asking about these Order IDs:")
    st.code("ORD101\nORD102\nORD103\nORD104\nORD105")

    st.divider()
    st.subheader("⚡ Quick Questions")
    quick_questions = [
        "Where is my order ORD101?",
        "Check status for ORD102",
        "What wireless earbuds do you have?",
        "Show me bundle deals and savings",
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

# 7. Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 8. Handle User Input
user_input = st.chat_input("Ask about products or enter your Order ID (e.g., ORD101)...") or selected_quick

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
        with st.spinner("Checking details..."):
            # Check if the message contains an Order ID like ORD101
            order_match = re.search(r"\bORD\d+\b", user_input, re.IGNORECASE)

            if order_match:
                order_id = order_match.group(0).upper()
                order_data = lookup_order(order_id)

                if order_data:
                    answer = (
                        f"Here are the live details for **{order_data['order_id']}**:\n\n"
                        f"- **Customer:** {order_data['customer_name']}\n"
                        f"- **Item Ordered:** {order_data['product_ordered']} (Qty: {order_data['quantity']})\n"
                        f"- **Total Paid:** {order_data['total_amount']}\n"
                        f"- **Current Status:** {order_data['order_status']}\n"
                        f"- **Current Location:** {order_data['current_location']}\n"
                        f"- **Expected Delivery:** {order_data['expected_delivery']}"
                    )
                else:
                    answer = (
                        f"I couldn't find any order matching **{order_id}**. "
                        "Please double-check your Order ID (for example, `ORD101`) or contact support@urbankart-demo.in."
                    )
            else:
                response = rag_chain.invoke({
                    "input": user_input,
                    "chat_history": chat_history,
                })
                answer = response["answer"]

            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
