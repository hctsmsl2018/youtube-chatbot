import streamlit as st

def init_state():
    st.session_state.setdefault("step", "get_query")
    st.session_state.setdefault("messages", [])