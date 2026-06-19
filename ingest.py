import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from pinecone import Pinecone, ServerlessSpec

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# --------------------------------------------------
# Configuration
# --------------------------------------------------
INDEX_NAME = "labour-index"
PDF_PATH = "labour.pdf"

# --------------------------------------------------
# Initialize Pinecone
# --------------------------------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)

# --------------------------------------------------
# Create Index if Not Exists
# --------------------------------------------------
existing_indexes = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,  # text-embedding-3-small
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print(f"Created Index: {INDEX_NAME}")

index = pc.Index(INDEX_NAME)

# --------------------------------------------------
# Load PDF
# --------------------------------------------------
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print(f"Loaded {len(documents)} pages")

# --------------------------------------------------
# Split Documents
# --------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Generated {len(chunks)} chunks")

# --------------------------------------------------
# Initialize Embedding Model
# --------------------------------------------------
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# --------------------------------------------------
# Generate Embeddings and Upsert
# --------------------------------------------------
batch_size = 100

for i in range(0, len(chunks), batch_size):

    batch_chunks = chunks[i:i + batch_size]

    texts = [doc.page_content for doc in batch_chunks]

    vectors = embeddings.embed_documents(texts)

    records = []

    for j, (doc, vector) in enumerate(zip(batch_chunks, vectors)):

        records.append(
            {
                "id": f"chunk-{i+j}",
                "values": vector,
                "metadata": {
                    "text": doc.page_content,
                    "page": doc.metadata.get("page", 0)
                }
            }
        )

    index.upsert(vectors=records)

    print(
        f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks"
    )

print("\nIndexing Completed Successfully!")