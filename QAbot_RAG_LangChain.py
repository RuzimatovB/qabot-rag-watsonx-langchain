"""
PDF Q&A Bot using Retrieval-Augmented Generation (RAG)
with IBM watsonx LLM + LangChain + Chroma.
"""

import warnings
warnings.filterwarnings('ignore')

from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.metanames import EmbedTextParamsMetaNames as EmbedParams
from langchain_ibm import WatsonxLLM, WatsonxEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA
import gradio as gr


def get_llm():
    """Return a watsonx LLM for question answering."""
    model_id = "mistralai/mixtral-8x7b-instruct-v01"
    parameters = {"temperature": 0.5, "max_tokens": 256}
    project_id = "skills-network"  # TODO: replace with your project
    return WatsonxLLM(
        model_id=model_id,
        url="https://us-south.ml.cloud.ibm.com",
        project_id=project_id,
        params=parameters,
    )


def watsonx_embedding():
    """Return embedding model for vector store."""
    embed_params = {
        EmbedParams.TRUNCATE_INPUT_TOKENS: 10,
        EmbedParams.RETURN_OPTIONS: {"input_text": True},
    }
    return WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr",
        url="https://us-south.ml.cloud.ibm.com",
        project_id="skills-network",  # TODO: replace
        params=embed_params,
    )


def document_loader(file):
    loader = PyPDFLoader(file.name)
    return loader.load()


def text_splitter(data):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        length_function=len,
    )
    return splitter.split_documents(data)


def vector_database(chunks):
    return Chroma.from_documents(chunks, watsonx_embedding())


def build_retriever(file):
    docs = document_loader(file)
    chunks = text_splitter(docs)
    return vector_database(chunks).as_retriever()


def retriever_qa(file, query):
    llm = get_llm()
    retriever = build_retriever(file)
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
    )
    return qa.invoke(query)["result"]


# Gradio app
rag_app = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF File", file_types=[".pdf"]),
        gr.Textbox(label="Your Question"),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="PDF Question and Answer Bot",
    description="Upload a PDF and ask questions; answers are generated using IBM watsonx + LangChain.",
)

if __name__ == "__main__":
    rag_app.launch()  # You can specify server_name / port if needed
