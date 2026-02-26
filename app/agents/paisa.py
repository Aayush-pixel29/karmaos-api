import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

# 1. Setup & Auth
load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# 2. Initialize Models (Using Gemini 2.5 Flash and Google Embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# 3. The RAG Setup Function
def setup_rag_pipeline():
    pdf_path = "data/statement.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"⚠️  WARNING: Could not find {pdf_path}. Please create the 'data' folder and add a PDF.")
        return None
        
    print("📄 Reading PDF and building Vector Database...")
    
    # A. Load the PDF using PyMuPDF (The fastest PDF parser)
    loader = PyMuPDFLoader(pdf_path)
    docs = loader.load()
    
    # B. Chunk the text so the LLM doesn't get overwhelmed
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # C. Create the local Vector Store (ChromaDB)
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    # D. Create the Retriever (The search engine)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # Get top 3 most relevant chunks
    
    # E. Create the QA Chain
    system_prompt = (
        "You are PAISA, the Financial & Document Analysis Agent for KarmaOS. "
        "Use the following pieces of retrieved context to answer the user's question. "
        "If the answer is not in the document, explicitly say that you cannot find it in the provided file. "
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# Build the database in memory when the module loads
paisa_chain = setup_rag_pipeline()

# 4. The Node Function (Hooks into the Orchestrator)
def paisa_agent_node(state):
    print("--- [PAISA is scanning documents...] ---")
    
    if not paisa_chain:
        return {**state, "agent_response": "Error: Document database not initialized. Please add data/statement.pdf"}
        
    user_msg = state.get("user_message", "")
    
    # Run the RAG pipeline to search the PDF and generate an answer
    response = paisa_chain.invoke({"input": user_msg})
    
    return {**state, "agent_response": response["answer"]}

# ---------------------------------------------------------
# Local Testing Block
# ---------------------------------------------------------
if __name__ == "__main__":
    # Change this question to ask something specific about the PDF you uploaded!
    test_state = {
        "user_message": "Summarize the main points of this document in 3 bullet points.",
        "user_profile": {"city": "Chakan", "student": True}
    }
    
    print("Sending request to PAISA...")
    if paisa_chain:
        result = paisa_agent_node(test_state)
        print("\n" + "="*50)
        print("PAISA'S FINAL RESPONSE:")
        print("="*50)
        print(result["agent_response"])