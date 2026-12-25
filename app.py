import os
from datetime import datetime, timedelta
import psycopg
from psycopg.rows import dict_row
import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(
    page_title="UrbanKart India | Customer Support",
    page_icon="🛍️",
    layout="centered",
)

st.title("🛍️ UrbanKart India Support")
st.caption("Place a new order, track delivery (e.g., ORD101), or cancel an existing order.")

api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
database_url = st.secrets.get("DATABASE_URL") or os.environ.get("DATABASE_URL")

if not api_key or not database_url:
    st.error("Missing GEMINI_API_KEY or DATABASE_URL in Streamlit Secrets.")
    st.stop()

os.environ["GEMINI_API_KEY"] = api_key

CATALOG = {
    "wireless earbuds pro": ("Wireless Earbuds Pro", 1999),
    "smart fitness band": ("Smart Fitness Band", 2499),
    "noise cancelling headphones": ("Noise Cancelling Headphones", 3499),
    "usb-c fast charger": ("USB-C Fast Charger", 899),
    "urbankart travel bundle": ("UrbanKart Travel Bundle", 4299),
    "work from home pack": ("Work From Home Pack", 4199),
}
def extract_text(content) -> str:
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        text = str(content)
    return text.strip() or "Please share your **Order ID** (for example, `ORD106`) so I can check or cancel that order for you."

def get_db_connection():
    return psycopg.connect(database_url, row_factory=dict_row, prepare_threshold=None)

@st.cache_resource
def get_retriever():
    loader = TextLoader("knowledge.txt", encoding="utf-8")
    raw_docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(raw_docs)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})

retriever = get_retriever()


@tool
def lookup_order(order_id: str) -> str:
    """Look up an existing order in PostgreSQL using its Order ID (e.g., ORD101)."""
    target = order_id.strip().upper()
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM orders WHERE UPPER(order_id) = %s", (target,))
                row = cur.fetchone()
    except Exception as e:
        st.error(f"Exact DB Error -> {type(e).__name__}: {e}")
        return f"Database Connection Error: {type(e).__name__}: {e}"

    if not row:
        return f"No order found with ID {target}."

    return (
        f"Order Found:\n"
        f"- Order ID: {row['order_id']}\n"
        f"- Customer: {row['customer_name']}\n"
        f"- Product: {row['product_ordered']} (Qty: {row['quantity']})\n"
        f"- Total Amount: {row['total_amount']}\n"
        f"- Status: {row['order_status']}\n"
        f"- Location: {row['current_location']}\n"
        f"- Expected Delivery: {row['expected_delivery']}"
    )


@tool
def create_order(customer_name: str, product_name: str, quantity: int, delivery_city: str) -> str:
    """
    Create a new order and save it into PostgreSQL.
    ONLY call this tool after the customer has provided ALL four required details:
    customer_name, product_name, quantity, and delivery_city.
    """
    if quantity < 1:
        return "Quantity must be at least 1."

    product_key = product_name.strip().lower()
    matched_product = None
    unit_price = 0

    for key, (official_name, price) in CATALOG.items():
        if key in product_key or product_key in key:
            matched_product = official_name
            unit_price = price
            break

    if not matched_product:
        available = ", ".join(name for name, _ in CATALOG.values())
        return f"Product '{product_name}' is not in our catalog. Available products: {available}."

    total_amount = f"₹{unit_price * int(quantity)}"
    expected_date = (datetime.now() + timedelta(days=4)).strftime("%d %b %Y")
    clean_name = customer_name.strip()
    clean_city = delivery_city.strip()

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT order_id FROM orders")
            existing_ids = {r["order_id"].strip().upper() for r in cur.fetchall()}

            new_num = 101 + len(existing_ids)
            while f"ORD{new_num}" in existing_ids:
                new_num += 1
            new_order_id = f"ORD{new_num}"

            cur.execute(
                """
                INSERT INTO orders (
                    order_id, customer_name, product_ordered, quantity,
                    total_amount, order_status, current_location, expected_delivery
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    new_order_id,
                    clean_name,
                    matched_product,
                    int(quantity),
                    total_amount,
                    "Order Placed",
                    f"Warehouse -> {clean_city}",
                    expected_date,
                ),
            )
        conn.commit()

    return (
        f"SUCCESS: Order saved to PostgreSQL!\n"
        f"- Order ID: {new_order_id}\n"
        f"- Customer: {clean_name}\n"
        f"- Product: {matched_product} (Qty: {int(quantity)})\n"
        f"- Total Amount: {total_amount}\n"
        f"- Status: Order Placed\n"
        f"- Delivery City: {clean_city}\n"
        f"- Expected Delivery: {expected_date}"
    )

@tool
def cancel_order(order_id: str) -> str:
    """Cancel an existing order in PostgreSQL by updating its status to 'Order Cancelled'."""
    target = order_id.strip().upper()
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT order_id, customer_name, order_status FROM orders WHERE UPPER(order_id) = %s",
                (target,),
            )
            row = cur.fetchone()
            if not row:
                return f"No order found with ID {target}."

            current_status = (row["order_status"] or "").strip().lower()
            if current_status == "delivered":
                return f"Order {target} has already been delivered and cannot be cancelled."
            if current_status == "order cancelled":
                return f"Order {target} is already marked as Order Cancelled."

            cur.execute(
                "UPDATE orders SET order_status = %s WHERE order_id = %s",
                ("Order Cancelled", row["order_id"]),
            )
        conn.commit()

    return f"SUCCESS: Order {target} for {row['customer_name']} has been updated to 'Order Cancelled'."
@tool
def lookup_orders_by_name(customer_name: str) -> str:
    """Find all orders in PostgreSQL belonging to a customer's name when they don't know their Order ID."""
    clean_name = customer_name.strip()
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM orders WHERE customer_name ILIKE %s ORDER BY created_at DESC",
                (f"%{clean_name}%",),
            )
            rows = cur.fetchall()

    if not rows:
        return f"No orders found under the name '{clean_name}'."

    results = [f"Orders found for '{clean_name}':"]
    for row in rows:
        results.append(
            f"- Order ID: {row['order_id']} | Product: {row['product_ordered']} (Qty: {row['quantity']}) | "
            f"Amount: {row['total_amount']} | Status: {row['order_status']} | City: {row['current_location']}"
        )
    return "\n".join(results)
    
tools = [lookup_order, lookup_orders_by_name, create_order, cancel_order]
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0).bind_tools(tools)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! 👋 Welcome to **UrbanKart India**. I can help you **place a new order**, **track an existing order** (e.g., `ORD101`), or **cancel an order**.",
        }
    ]

with st.sidebar:
    st.header("🛍️ Quick Actions")
    quick_questions = [
        "I want to place a new order",
        "Show me all products and prices",
        "Where is my order ORD101?",
        "I want to cancel order ORD104",
    ]
    selected_quick = None
    for q in quick_questions:
        if st.button(q, use_container_width=True):
            selected_quick = q

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared! How can I help you today?"}
        ]
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Type your message, order details, or Order ID...") or selected_quick

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            docs = retriever.invoke(user_input)
            context_text = "\n\n".join(d.page_content for d in docs)

            system_instruction = SystemMessage(
                content=(
                    "You are a helpful customer support assistant for UrbanKart India.\n"
                    "You have live PostgreSQL tools to look up orders, create new orders, and cancel orders.\n\n"
                    "RULES FOR PLACING AN ORDER:\n"
                    "1. Collect ALL 4 details: customer_name, product_name, quantity, delivery_city.\n"
                    "2. If any are missing, politely ask for them before calling `create_order`.\n"
                    "3. Once collected, call `create_order` and share the confirmed Order ID and summary.\n\n"
                    
                    "RULES FOR CANCELLING AN ORDER:\n"
                    "- NEVER guess or cancel a random Order ID like ORD101 if the user hasn't given one.\n"
                    "- If the customer gives their name instead of an Order ID (e.g., 'Cancel order for Rohan Sharma'), FIRST call `lookup_orders_by_name` to find their exact Order ID.\n"
                    "- If only ONE active (non-cancelled, non-delivered) order is found for that name, confirm the Order ID and product details or cancel that exact Order ID. If multiple orders exist, list them and ask which Order ID they want to cancel.\n\n"
                 
                   
                    "GENERAL RULES:\n"
                    "- Use ONLY the catalog and policies below.\n"
                    "- If unsure, direct to support@urbankart-demo.in or WhatsApp +91-98765-43210.\n\n"
                    f"Store Context:\n{context_text}"
                )
            )

            conversation = [system_instruction]
            for m in st.session_state.messages[1:]:
                if m["role"] == "user":
                    conversation.append(HumanMessage(content=m["content"]))
                elif m["role"] == "assistant":
                    conversation.append(AIMessage(content=m["content"]))
                    
            ai_msg = llm.invoke(conversation)
            answer = ""

            if ai_msg.tool_calls:
                conversation.append(ai_msg)
                tool_map = {t.name: t for t in tools}

                for tool_call in ai_msg.tool_calls:
                    selected_tool = tool_map[tool_call["name"]]
                    tool_output = selected_tool.invoke(tool_call["args"])
                    conversation.append(
                        ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])
                    )

                final_response = llm.invoke(conversation)
                answer = extract_text(final_response.content)
            else:
                answer = extract_text(ai_msg.content)

            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
            
           

     
