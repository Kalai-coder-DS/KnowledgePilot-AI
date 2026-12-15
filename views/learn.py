import streamlit as st

from knowledgepilot.ui.components import card, explainer, page_header

page_header(
    "Learn",
    "How KnowledgePilot turns your files into cited answers, in plain language.",
)
explainer(
    what="Explains how KnowledgePilot AI works, in plain language.",
    why="You do not need any AI background to use the app well.",
    how="Read the steps below, then check the glossary when a term is unfamiliar.",
    results="Nothing to interpret here. This page is a guide.",
)

st.subheader("How an answer is made")
steps = [
    ("1. Read", "The app pulls the text out of your file, page by page."),
    ("2. Split", "Long text is cut into short passages so the right part can be found."),
    ("3. Understand", "Each passage is turned into numbers that describe its meaning."),
    ("4. Find", "Your question is compared with every passage to find the closest ones."),
    ("5. Answer", "The AI writes an answer using only those passages, and cites them."),
]
cols = st.columns(len(steps))
for col, (title, body) in zip(cols, steps, strict=True):
    with col:
        card(title, body)

st.subheader("Glossary")
glossary = {
    "Chunk": "A short passage of a document, about a paragraph long. Searching works on chunks.",
    "Embedding": "A list of numbers that represents the meaning of a passage. Passages with "
    "similar meaning get similar numbers.",
    "Vector database": "Stores the embeddings so the app can quickly find passages with similar "
    "meaning, even when your question uses different words.",
    "Retrieval": "Finding the passages most relevant to your question.",
    "RAG": "Retrieval-Augmented Generation. The AI first retrieves passages from your documents, "
    "then writes an answer based only on them.",
    "Citation": "A reference to the document and page an answer came from.",
    "Similarity threshold": "The minimum closeness a passage needs before the app will use it. "
    "Below it, the app says the documents do not contain enough information.",
}
for term, meaning in glossary.items():
    with st.expander(term):
        st.write(meaning)

st.subheader("Your data")
st.write(
    "Documents, search data and chats are stored on this computer in the `data` folder until you "
    "delete them. When you ask a question, only the question and a few matching passages are sent "
    "to the AI provider you configured. Uploading, indexing and searching stay on your computer."
)
