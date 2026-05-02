import streamlit as st

from components.conversation_view import conversation_view

def get_query():
    if "error_shown" not in st.session_state:
        st.session_state.error_shown = False

    with st.container():
        with st.container(horizontal=True):
            user_input = st.text_input("query", placeholder="Enter your query", label_visibility="collapsed", width="stretch", key="query")
            submitted = st.button(":material/send:", on_click=_handle_submit, shortcut="Enter")

        if st.session_state.error_shown:
            st.error("Please enter a query.")

def prepare_chat():
    status = st.empty()

    status.write("Loading embeddings and transcription models...")

    from services.db_initializer import DBInitializer

    db_initializer = DBInitializer(st.session_state.query)

    num_videos = db_initializer.get_videos()

    if num_videos > 0:
        progress_placeholder = st.empty()
        progress = progress_placeholder.progress(0)

        for video in range(num_videos):
            vid_num = video + 1

            status.write(f"Downloading and transcribing video ({vid_num}/{num_videos})...")

            db_initializer.download_and_transcribe(video)

            progress.progress((vid_num) / num_videos)

        progress_placeholder.empty()

        status.write("Filtering top videos...")

        db_initializer.filter_top_videos()

    status.write("Loading language model...")

    from services.chat_manager import ChatManager

    st.session_state.chat_manager = ChatManager()
    
    st.session_state.step = "chat"

def chat():
    st.session_state.setdefault("generating", True)
    
    conversation_view()

    st.chat_input("Type your message here...", key="prompt", disabled=st.session_state.generating, on_submit=_handle_send_message)

    if st.session_state.generating:
        _generate()

def _handle_submit():
    if st.session_state.query.strip():
        st.session_state.error_shown = False
        st.empty()
        
        st.session_state.messages.append({"role": "user", "content": st.session_state.query})
        st.session_state.step = "prepare_chat"
    else:
        st.session_state.error_shown = True

def _handle_send_message():
    st.session_state.generating = True

    st.session_state.messages.append({"role": "user", "content": st.session_state.prompt})

def _generate():
    prompt = st.session_state.prompt if st.session_state.get("prompt", None) else st.session_state.query

    with st.chat_message("assistant"):
        streamer = st.session_state.chat_manager.get_streamer(prompt)

        try:
            with st.spinner("Generating..."):
                response = next(streamer)

            placeholder = st.empty()
            
            placeholder.markdown(response)

            for chunk in streamer:
                response += chunk
                placeholder.markdown(response)
        except StopIteration:
            response = ""
            st.markdown(response)

        st.session_state.generating = False

    st.session_state.chat_manager.update_history(prompt, response)
    st.session_state.messages.append({"role": "assistant", "content": response})

    st.rerun()