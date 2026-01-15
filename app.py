
import streamlit as st
import pickle
import json
import google.generativeai as genai
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import re

# 1. Page Configuration
st.set_page_config(page_title="AdEngage Experience AI", page_icon="🤖")
st.title("🏨 Experience Recommendation Assistant")

# 2. Setup API & Model
API_KEY = "AIzaSyDPihogur5SNM-EAviHXIYGP-2nSI6mmG4"
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel('gemini-pro')


# 3. Load ML Assets
@st.cache_resource
def load_all_assets():
    try:
        with open('recommender_model.pkl', 'rb') as f:
            data = pickle.load(f)
        return data['dataframe'], data['tfidf_vectorizer']
    except Exception as e:
        st.error(f"Error: Pickle file not found! {e}")
        return None, None


df, tfidf = load_all_assets()


# 4. Smart AI Extraction Logic
def get_entities_from_ai(user_query):
    locations_list = df['location'].unique().tolist()
    prompt = f"""
    Analyze user query: "{user_query}"
    Task: Extract location, budget, and mood.
    Valid Locations: {locations_list}
    Return ONLY JSON. Example: {{"location": "Bandra", "budget": 2000, "mood": "romantic"}}
    If user says 'yes', 'no', or 'hello', return empty JSON {{}}.
    """
    try:
        response = model.generate_content(prompt)
        match = re.search(r'\{.*\}', response.text.strip(), re.DOTALL)
        if match:
            return json.loads(match.group())
        return {}
    except:
        return {}


# 5. Fixed Recommendation Engine
def recommend(mood, location, budget):
    mask = df['location'].str.contains(location, case=False, na=False)
    filtered = df[mask].copy()

    if budget:
        filtered['budget'] = pd.to_numeric(filtered['budget'], errors='coerce')
        filtered = filtered[filtered['budget'] <= int(budget)]

    if filtered.empty:
        return None

    query_vec = tfidf.transform([mood if mood else "experience"])
    matrix = tfidf.transform(filtered['clean_content'])
    scores = cosine_similarity(query_vec, matrix).flatten()
    top_indices = scores.argsort()[-3:][::-1]
    return filtered.iloc[top_indices]


# 6. Streamlit Chat Interface
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "context" not in st.session_state:
    st.session_state.context = {"location": None, "budget": None, "mood": None}

# Display history
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.write(chat["content"])

# User Input
if user_input := st.chat_input("Tell me what you are looking for..."):
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Logic: Handle "yes/no" or conversational fillers
    if user_input.lower() in ["yes", "yeah", "sure", "ok"]:
        st.session_state.context = {"location": None, "budget": None, "mood": None}
        ans = "Great! Where would you like to go next?"
    else:
        # AI Extraction
        extracted = get_entities_from_ai(user_input)
        if extracted.get('location'): st.session_state.context['location'] = extracted['location']
        if extracted.get('budget'): st.session_state.context['budget'] = extracted['budget']
        if extracted.get('mood'): st.session_state.context['mood'] = extracted['mood']

        # Manual Check
        loc_list_lower = [l.lower() for l in df['location'].unique().tolist()]
        if user_input.lower() in loc_list_lower:
            st.session_state.context['location'] = user_input.title()
        elif user_input.isdigit():
            st.session_state.context['budget'] = int(user_input)

        # Build Assistant Response
        ctx = st.session_state.context
        if ctx['location'] and ctx['budget']:
            results = recommend(ctx['mood'], ctx['location'], ctx['budget'])
            if results is not None:
                st.write(f"Found these in {ctx['location']} under ₹{ctx['budget']}:")
                for _, row in results.iterrows():
                    st.success(f"✨ **{row['title']}** - ₹{row['budget']}")
                ans = "Hope you like these! Do you want to search for something else?"
                st.session_state.context = {"location": None, "budget": None, "mood": None}
            else:
                ans = f"Sorry, no results found in {ctx['location']} for ₹{ctx['budget']}. Try a higher budget?"
                st.session_state.context['budget'] = None
        elif not ctx['location']:
            ans = "Which location are you interested in? (Bandra, Lonavala, Thane, etc.)"
        else:
            ans = f"What is your maximum budget for {ctx['location']}?"

    with st.chat_message("assistant"):
        st.write(ans)
    st.session_state.chat_history.append({"role": "assistant", "content": ans})
