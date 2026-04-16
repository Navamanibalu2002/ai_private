import os
from dotenv import load_dotenv

load_dotenv()

# -------------------------------
# LANGCHAIN IMPORTS
# -------------------------------
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.memory.buffer import ConversationBufferMemory
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# -------------------------------
# CONFIG
# -------------------------------
SYSTEM_PROMPT = """You are a helpful travel assistant. Answer user queries about flights, hotels, and activities. Ask clarifying questions if information is missing."""

# -------------------------------
# LLM SETUP
# -------------------------------
def get_llm():
    return ChatVertexAI(
        project=os.getenv("GOOGLE_PROJECT"),
        location=os.getenv("GOOGLE_LOCATION"),
        model=os.getenv("GOOGLE_MODEL", "gemini-1.5-pro-preview-0409"),
        temperature=0
    )


def get_embeddings():
    return VertexAIEmbeddings(
        project=os.getenv("GOOGLE_PROJECT"),
        location=os.getenv("GOOGLE_LOCATION"),
        model=os.getenv("GOOGLE_EMBEDDING_MODEL", "textembedding-gecko@001")
    )


# -------------------------------
# DATA LOADING
# -------------------------------
def load_documents():
    loaders = {
        "flights": CSVLoader("flights.csv"),
        "hotels": CSVLoader("hotels.csv"),
        "activities": CSVLoader("activities.csv")
    }

    docs = {key: loader.load() for key, loader in loaders.items()}
    return docs


# -------------------------------
# TEXT SPLITTING
# -------------------------------
def split_documents(documents):
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return {key: splitter.split_documents(docs) for key, docs in documents.items()}


# -------------------------------
# VECTOR STORE
# -------------------------------
def create_vectorstores(split_docs, embedding_model):
    return {
        key: FAISS.from_documents(chunks, embedding_model)
        for key, chunks in split_docs.items()
    }


# -------------------------------
# PROMPT
# -------------------------------
def get_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """Conversation History:
{chat_history}

Context:
{context}

Question:
{input}
""")
    ])


# -------------------------------
# RAG CHAINS
# -------------------------------
def create_chains(vectorstores, llm, prompt):
    chains = {}
    for key, store in vectorstores.items():
        retriever = store.as_retriever()
        chains[key] = create_retrieval_chain(
            retriever,
            create_stuff_documents_chain(llm, prompt)
        )
    return chains


# -------------------------------
# TOOL FUNCTIONS
# -------------------------------
def build_tools(chains):

    def make_tool(name, chain):
        def tool_fn(query: str):
            result = chain.invoke({"input": query, "chat_history": ""})
            return result["answer"]
        return Tool(name=name, func=tool_fn, description=f"Use for {name.lower()} queries")

    return [
        make_tool("Flight Search", chains["flights"]),
        make_tool("Hotel Search", chains["hotels"]),
        make_tool("Activity Search", chains["activities"]),
    ]


# -------------------------------
# AGENT SETUP
# -------------------------------
def create_agent(tools, llm):
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        memory=memory,
        verbose=True
    )


# -------------------------------
# MAIN APP
# -------------------------------
def main():
    print("\n🧳 Conversational Travel Assistant (Gemini)\n")

    llm = get_llm()
    embeddings = get_embeddings()

    documents = load_documents()
    split_docs = split_documents(documents)
    vectorstores = create_vectorstores(split_docs, embeddings)

    prompt = get_prompt()
    chains = create_chains(vectorstores, llm, prompt)
    tools = build_tools(chains)

    agent = create_agent(tools, llm)

    while True:
        query = input("Ask: ")
        if query.lower() == "exit":
            break

        try:
            response = agent.invoke({"input": query})
            print("Answer:", response["output"], "\n")
        except Exception as e:
            print("Error:", str(e))


if __name__ == "__main__":
    main()