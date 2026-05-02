from operator import itemgetter

from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

MODEL = "Qwen/Qwen3-4B-Instruct-2507"

def format_context(documents):
    return "\n\n".join(f"Document: {doc.page_content}" for doc in documents)

def chat(db, prompt):
    quant_config = BitsAndBytesConfig(load_in_4bit=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant_config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, quantization_config=quant_config, use_fast=True)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024)
    llm = HuggingFacePipeline(pipeline=pipe)
    chat = ChatHuggingFace(llm=llm)

    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    history = []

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

    chain = (
        {
            "context": itemgetter("question") | retriever | format_context,
            "question": itemgetter("question"),
            "history": itemgetter("history")
        }
        | llm_prompt
        | chat
        | StrOutputParser()
    )

    print(f"You: {prompt}")
    
    while True:
        message = ""

        for chunk in chain.stream({"question": prompt, "history": history}):
            message += chunk

            print(chunk, end="", flush=True)
        
        history.extend([HumanMessage(prompt), AIMessage(message)])

        prompt = input("\nYou: ")