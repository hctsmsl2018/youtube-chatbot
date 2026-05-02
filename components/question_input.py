import streamlit as st

def handle_submit(submit_action):
    if st.session_state.query.strip():
        st.session_state.error_shown = False
        st.empty()
        submit_action()
    else:
        st.session_state.error_shown = True

def question_input(submit_action):
    if "error_shown" not in st.session_state:
        st.session_state.error_shown = False

    with st.container():
        with st.container(horizontal=True):
            user_input = st.text_input("query", placeholder="Enter your query", label_visibility="collapsed", width="stretch", key="query")
            submitted = st.button(":material/send:", on_click=lambda: handle_submit(submit_action), shortcut="Enter")

        if st.session_state.error_shown:
            st.error("Please enter a query.")