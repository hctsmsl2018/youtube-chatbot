import streamlit as st

from components.stages import get_query, prepare_chat, chat

from state.session import init_state

def main():
    init_state()
    
    match (st.session_state.step):
        case "get_query":
            get_query()
        case "prepare_chat":
            prepare_chat_placeholder = st.empty()

            with prepare_chat_placeholder.container():
                prepare_chat()

            prepare_chat_placeholder.empty()

            chat()
        case "chat":
            chat()

if __name__ == "__main__":
    main()