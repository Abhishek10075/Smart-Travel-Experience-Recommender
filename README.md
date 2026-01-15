# AI-Powered Experience Recommendation Assistant

### Approach
I built a hybrid recommendation system that combines **Rule-based Filtering** (for Location and Budget) and **Content-based Filtering** (for Mood/Intent).

### Tech Stack
* **Python**: Core logic.
* **Streamlit**: For the interactive Web UI.
* **Scikit-learn**: TF-IDF Vectorization and Cosine Similarity.
* **NLTK**: For text cleaning (Lemmatization & Stopwords).
* **Pickle**: For model persistence and fast loading.

### Scalability (For Real-Time Use)
* **Vector Databases**: For millions of rows, I would use **Pinecone** or **FAISS** instead of calculating similarity in memory.
* **LLM Integration**: To make the chat more natural, we can integrate **GPT-4** to handle complex user queries.
* **Cold Start Problem**: For new users with no history, the system will recommend "Trending" experiences or the most popular activities in their specific location.

### How to Run
1. Install requirements: `pip install streamlit pandas scikit-learn nltk`
2. Run the app: `streamlit run app.py`