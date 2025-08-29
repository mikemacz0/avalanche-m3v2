import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Avalanche Streamlit App")

# --- Snowflake Connection ---
try:
    session = st.connection("snowflake").session()
except Exception as e:
    st.error(f"❌ Snowflake connection failed: {e}")
    st.stop()

# --- Load Data ---
try:
    query = "SELECT * FROM REVIEWS_WITH_SENTIMENT"
    df_reviews = session.sql(query).to_pandas()
except Exception as e:
    st.error(f"❌ Failed to load data: {e}")
    st.stop()

# Convert date columns
if "REVIEW_DATE" in df_reviews.columns:
    df_reviews["REVIEW_DATE"] = pd.to_datetime(df_reviews["REVIEW_DATE"], errors="coerce")
if "SHIPPING_DATE" in df_reviews.columns:
    df_reviews["SHIPPING_DATE"] = pd.to_datetime(df_reviews["SHIPPING_DATE"], errors="coerce")

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["📊 Visualizations", "📁 Data Explorer", "💬 Chatbot"])

# --- Tab 1 ---
with tab1:
    st.subheader("Average Sentiment by Product")
    try:
        product_sentiment = df_reviews.groupby("PRODUCT")["SENTIMENT_SCORE"].mean().sort_values()
        fig, ax = plt.subplots()
        product_sentiment.plot(kind="barh", ax=ax, title="Average Sentiment by Product")
        ax.set_xlabel("Sentiment Score")
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"⚠️ Visualization error: {e}")

# --- Tab 2 ---
with tab2:
    st.subheader("Filter by Product")
    product = st.selectbox("Choose a product", ["All Products"] + list(df_reviews["PRODUCT"].unique()))

    if product != "All Products":
        filtered_data = df_reviews[df_reviews["PRODUCT"] == product]
    else:
        filtered_data = df_reviews

    st.subheader(f"📁 Reviews for {product}")
    st.dataframe(filtered_data)

    st.subheader(f"Sentiment Distribution for {product}")
    try:
        fig, ax = plt.subplots()
        filtered_data["SENTIMENT_SCORE"].hist(ax=ax, bins=20)
        ax.set_title("Distribution of Sentiment Scores")
        ax.set_xlabel("Sentiment Score")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
    except Exception as e:
        st.error(f"⚠️ Histogram error: {e}")

# --- Tab 3: Chatbot ---
with tab3:
    st.subheader("💬 Chat with Your Data")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask a question about your data..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Instead of passing whole df, summarize to avoid token overflow
                    sample_text = df_reviews.head(20).to_string(index=False)

                    response = session.sql(
                        """
                        SELECT SNOWFLAKE.CORTEX.COMPLETE(
                            'claude-3-5-sonnet',
                            ?
                        )
                        """,
                        params=[f"Use the dataset sample below to answer:\n\n{sample_text}\n\nQuestion: {user_input}"]
                    ).collect()[0][0]
                except Exception as e:
                    response = f"⚠️ Cortex error: {e}"

                st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
