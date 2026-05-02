from operator import itemgetter

from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_qdrant import QdrantVectorStore

from services.vector_db import get_connection

MODEL = "Qwen/Qwen3-4B-Instruct-2507"

class ChatManager:
    def __init__(self):
        quant_config = BitsAndBytesConfig(load_in_4bit=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant_config)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, quantization_config=quant_config, use_fast=True)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024)
        llm = HuggingFacePipeline(pipeline=pipe)
        chat = ChatHuggingFace(llm=llm)

        retriever = get_connection().as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        llm_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer the question. "
                "If you don't know the answer, say that you don't know."),
                MessagesPlaceholder("history"),
                ("system", "Context:\n\n{context}"),
                ("user", "{question}")
            ]
        )

        self._history = []
        self._chain = (
            {
                "context": itemgetter("question") | retriever | self._format_context,
                "question": itemgetter("question"),
                "history": itemgetter("history")
            }
            | llm_prompt
            | chat
            | StrOutputParser()
        )

    def get_streamer(self, prompt):
        return self._chain.stream({"question": prompt, "history": self._history})
        
    def update_history(self, prompt, response):
        self._history.extend([HumanMessage(prompt), AIMessage(response)])

    def _format_context(self, documents):
        return "\n\n".join(f"Document: {doc.page_content}" for doc in documents)