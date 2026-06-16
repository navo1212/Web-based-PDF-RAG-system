from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import shutil
import os

app = FastAPI()

# Enable CORS so your local HTML file can securely send requests to the FastAPI server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "uploaded_files"
CHROMA_DIR = "chroma_db"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize local, free text embedding model (runs entirely on your CPU via HuggingFace)
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@app.get("/")
def check_status():
    return {"message": "API Backend Server is Online!"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Error: File must be a valid PDF.")
    
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    
    # Save incoming web file stream into the local server directory
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # 1. Load document using Langchain PyPDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # 2. Chunk text to fit standard context windows
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        
        # 3. Embed chunks and save directly to ChromaDB
        db = Chroma.from_documents(chunks, embedding_model, persist_directory=CHROMA_DIR)
        db.persist()
        
        # Clean temporary file storage from disk
        os.remove(file_path)
        
        return {"status": "Success", "message": f"'{file.filename}' processed & embedded successfully into ChromaDB."}
        
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"RAG Error: {str(e)}")

@app.post("/ask")
async def ask_question(question: str = Form(...)):
    try:
        # Check if index exists
        if not os.path.exists(CHROMA_DIR):
            raise HTTPException(status_code=400, detail="No documents indexed yet. Please upload a PDF first.")
            
        # Reconnect to local Chroma instance
        db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
        
        # Pull top 3 relevant paragraphs matched from the user query
        docs = db.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        if not context:
            return {"answer": "No relevant text matched your query in the database index."}
            
        # --- PLACEHOLDER RESPONSE GENERATION ---
        # Simply returns the raw context chunks found inside your PDF. 
        # You can substitute this with your custom LLM generation wrapper!
        formatted_response = f"**System Context Retrieved From PDF:**\n\n{context}"
        
        return {"answer": formatted_response}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)