# 📄 PDF Question & Answer Bot (RAG with IBM watsonx + LangChain)

This project demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline that lets users upload a PDF and ask questions.  
It uses **IBM watsonx LLMs** with **LangChain** and **Chroma** for vector search, and provides a web UI via **Gradio**.

---

## ⚙️ Tech Stack
- **Language**: Python
- **Libraries**: `ibm-watsonx-ai`, `langchain`, `langchain-community`, `langchain-ibm`, `chromadb`, `pypdf`, `gradio`

---

## 🚀 How to Run
```bash
# create and activate virtual environment
python3 -m venv my_env
source my_env/bin/activate

# install dependencies
pip install -r requirements.txt

# run the app
python app.py
```

## 📌 Skills Highlighted
- Retrieval-Augmented Generation (RAG)
- Large Language Model integration (IBM watsonx)
- LangChain document loaders, text splitting, and vector stores
- Building simple AI web apps with Gradio

---

## 📌 Attribution Note

This project was inspired by an assignment from the IBM AI Engineering Professional Certificate (Coursera/IBM). The original exercise provided the problem statement and baseline structure. I extended and modified the code to create a polished project for my portfolio.