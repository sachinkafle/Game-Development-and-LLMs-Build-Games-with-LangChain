# 🧠 Mastering OpenAI, LangChain, and Agentic Systems
**A Hands-on Course for Developers and AI Enthusiasts**

## 📘 Overview
This course takes you from the fundamentals of OpenAI function calling to building intelligent, context-aware applications with **LangChain**, **Retrieval-Augmented Generation (RAG)**, and **AI Agents**. You’ll gain both theoretical understanding and practical experience, culminating in the development of **two fully interactive AI-powered games** — one using **Agent Threading** and another powered by **RAG-based Agents**.

## 🚀 Course Objectives
By the end of this course, you’ll be able to:
- Integrate **OpenAI functions** for dynamic, controlled AI behavior  
- Design and implement **LangChain input/output pipelines**  
- Use **Prompt Templates**, **Chains**, **Callbacks**, and **Memory** effectively  
- Employ **OpenAI Tool Functions** for structured, multi-step reasoning  
- Build and deploy **Retrieval-Augmented Generation (RAG)** systems  
- Create **custom Agents** that think, plan, and act dynamically  
- Implement **two advanced AI Games** using Agent Threading and RAG Agents  

## 🧩 Modules Breakdown
### 1. OpenAI Functions
### 2. LangChain Inputs and Outputs
### 3. Prompt Templates
### 4. Chains
### 5. Callbacks
### 6. Memory
### 7. OpenAI Tool Functions
### 8. Retrieval-Augmented Generation (RAG)
### 9. Agents

## 🎮 Projects & Games
### Game 1: Agent Threading Adventure
### Game 2: RAG Quest

## 🧠 Prerequisites
- Intermediate Python programming  
- Basic understanding of APIs and JSON  

## 🧰 Tech Stack
- Python 3.10+  
- LangChain  
- OpenAI API  
- FAISS / ChromaDB  
- Streamlit / Gradio (optional UI)

## 📂 Repository Structure
```
├── 01_openai_functions/
├── 02_langchain_io/
├── 03_prompt_templates/
├── 04_chains/
├── 05_callbacks/
├── 06_memory/
├── 07_tool_functions/
├── 08_rag/
├── 09_agents/
├── 10_games/
│   ├── agent_threading_game/
│   └── rag_agent_game/
├── data/
├── requirements.txt
└── README.md
```

## ⚙️ Setup Instructions
```bash
git clone https://github.com/<your-repo>/mastering-langchain-agents.git
cd mastering-langchain-agents
python -m venv venv
source venv/bin/activate   # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key_here"
```

## 🧩 Example Usage
```python
from langchain import OpenAI, LLMChain, PromptTemplate
prompt = PromptTemplate(input_variables=["topic"], template="Explain {topic} in simple terms.")
chain = LLMChain(llm=OpenAI(model="gpt-4"), prompt=prompt)
print(chain.run("RAG in LangChain"))
```

## 📜 License
MIT License © 2025 Aditya Raj Poudel

## 👨‍🏫 Instructor
**Aditya Raj Poudel**  
AI Engineer | Researcher | Udemy Premium Instructor  
Teaching AI, LangChain, and Agent Systems for real-world innovation.
