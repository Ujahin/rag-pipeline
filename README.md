# Semantic RAG for PDF Documents

A command-line Retrieval-Augmented Generation (RAG) application that lets you ask questions about one or more PDF documents. It retrieves relevant passages from your PDFs and sends those passages to a Large Language Model (LLM) to generate an answer with page references.

The project combines **local document processing and vector search** with **LLM answer generation through the Groq API**. Your PDFs, extracted text, embeddings, and vector index are stored on your computer. Only the retrieved passages and your question are sent to Groq for answer generation.

 **I used a pdf of book about the concept of machine learning** available in the data folder. So when I ask any question related to machine learning, it gives answer after the rage pipeline execution.  

 Example 1:  
 <img width="645" height="158" alt="image" src="https://github.com/user-attachments/assets/68d4e619-d4c3-47b7-834c-4254f29ff59a" />   

 Example 2:  
 <img width="641" height="266" alt="image" src="https://github.com/user-attachments/assets/6f804e9e-e01f-4ff1-9b05-3b807b2bcd43" />

 



## How the RAG Pipeline Works

When you add PDFs and ask a question, the application follows this process:

1. **PDF ingestion — PyMuPDF**  
   Reads every PDF in `data/`, extracts selectable text page by page, and keeps the original file name and page numbers. Scanned PDFs that contain only images need OCR before they can be searched.

2. **Text chunking — sentence-aware splitting**  
   Splits extracted text into smaller, overlapping passages. The default chunk size is 1,000 characters with 200 characters of overlap. Each chunk keeps its source PDF and page range so the application can cite where information came from.

3. **Embedding generation — Sentence Transformers and BGE**  
   `BAAI/bge-small-en-v1.5` converts each passage into a numerical vector. The same model converts a user's question into a vector. The embedding model runs locally after its first download from Hugging Face; it does not require an embedding API key.

4. **Vector storage and retrieval — NumPy**  
   The application saves the vectors and their associated text locally in `index/`. When a question is asked, it compares the question vector with the stored document vectors using cosine similarity and selects the most relevant passages (Top-K retrieval). This project uses a lightweight NumPy-based vector store; it does **not** use FAISS, ChromaDB, or a hosted vector database.

5. **Answer generation — Groq API**  
   The retrieved passages and the user's question are sent to the configured language model through the Groq API. The prompt instructs the model to answer using the supplied passages and include PDF page references. A Groq API key and an internet connection are required for this step.

### Pipeline at a Glance

```text
PDF files in data/
        |
        v
PyMuPDF: extract text and page numbers
        |
        v
Chunking: split text into overlapping passages
        |
        v
BGE: convert passages into embeddings (locally)
        |
        v
NumPy vector store: save embeddings and search by similarity
        |
        v
Retrieve the most relevant passages
        |
        v
Groq API + configured LLM: generate an answer with page references
        |
        v
Answer and source passages displayed in the terminal
```

## Project Structure

```text
semantic-rag/
|-- data/                 # PDF documents to search
|-- index/                # Generated vector index and metadata
|-- src/
|   |-- config.py         # Environment variables and application settings
|   |-- ingest.py         # PDF extraction and text chunking
|   |-- vector_store.py   # BGE embeddings and NumPy vector search/storage
|   |-- llm.py            # Groq API client and answer generation
|   `-- pipeline.py       # Connects ingestion, retrieval, and generation
|-- .env.example          # Example environment configuration
|-- .gitignore
|-- main.py               # Command-line entry point
|-- requirements.txt      # Python dependencies
`-- README.md
```

## Requirements

- Windows 10/11 (the commands below use Windows and Git Bash; the Python project can also run on other platforms with a compatible Python environment).
- Anaconda or Miniconda with Python 3.11.
- Internet access for the first embedding-model download and for Groq answer generation.
- A Groq API key from [Groq Console](https://console.groq.com/).

## Setup and Installation (Windows + Anaconda)

### 1. Get the project

Download or clone the project, extract it if it is a ZIP file, and open the **inner `semantic-rag` folder** in VS Code. This is the folder containing `main.py`, `src/`, `data/`, and `requirements.txt`.

Open a VS Code terminal. The commands below assume you are using Git Bash. If you use Anaconda Prompt or PowerShell, the Conda and Python commands are the same; use the PowerShell file-copy command shown in Step 4 when needed.

### 2. Create and activate a Conda environment

Create the environment once:

```bash
conda create -n semantic-rag python=3.11 -y
```

Activate it:

```bash
conda activate semantic-rag
```

If you have already created this environment, just activate it. In VS Code, select the same interpreter using `Ctrl+Shift+P` -> `Python: Select Interpreter` -> `semantic-rag`.

### 3. Install Python dependencies

Run these commands from the project root (the folder containing `requirements.txt`):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Create and configure `.env`

Create a local `.env` file from the example.

Git Bash:

```bash
cp .env.example .env
```

PowerShell:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Get your key from [Groq Console](https://console.groq.com/). The `openai/` prefix is part of the model ID: the request is still sent to Groq using your Groq API key. You can change `GROQ_MODEL` to another model ID currently available on Groq.

**Keep your API key private.** Do not upload or commit `.env`, and do not paste the key into messages or screenshots. The `.gitignore` file excludes `.env` from Git.

### 5. Add PDF documents

Put the PDFs you want to search in the `data/` folder. The project includes `data/ml.pdf` as an example. You can add multiple PDFs; the application indexes all PDF files in this folder.

The current extractor reads selectable PDF text. Image-only scanned documents must be OCR-processed before ingestion.

### 6. Check the configuration

Before starting the model, verify that the `.env` file, Groq key, and PDF files are detected:

```bash
python main.py --check-config
```

This check does not print your API key, download the embedding model, or send a request to Groq. It only checks the local configuration and PDF files.

### 7. Run the application

Start interactive question-and-answer mode:

```bash
python main.py
```

Enter a question when the terminal shows `Question>`. Type `exit` to close the application.

## Useful Commands

Ask one question and exit:

```bash
python main.py -q "What is the main topic of this book?"
```

Show the retrieved passages along with the answer:

```bash
python main.py -q "What is the main topic of this book?" --show-chunks
```

Change the number of passages retrieved (the default is 5):

```bash
python main.py --top-k 3
```

Force the application to rebuild the index:

```bash
python main.py --rebuild
```

## First Run and Future Runs

On the first run, the application downloads `BAAI/bge-small-en-v1.5` from Hugging Face, reads the PDFs, creates chunks and embeddings, and saves the vector index in `index/`. The first run can take longer because the model must be downloaded and the documents must be indexed.

On later runs, the downloaded model and saved index are reused. The application checks a fingerprint based on the PDF contents and relevant embedding/chunking settings. If a PDF is added, removed, or changed, or those settings change, the index is rebuilt automatically. You can also rebuild it manually with `python main.py --rebuild`.

When you close VS Code, you do not need to reinstall the packages or download the model again. Next time, open the project folder, activate the Conda environment, and run the application:

```bash
conda activate semantic-rag
python main.py
```

## Troubleshooting

### `GROQ_API_KEY is missing`

Check that `.env` is in the same folder as `main.py` and contains a non-empty `GROQ_API_KEY=...` line. Run `python main.py --check-config` to check it without revealing the key.

### Groq returns `model_not_found` (404)

The configured model ID may be retired or unavailable to your account. Set `GROQ_MODEL` in `.env` to a model ID currently listed in the [Groq supported models](https://console.groq.com/docs/models) documentation. The example configuration uses `openai/gpt-oss-120b`.

### SSL certificate path error on Windows

If Python or the Groq client reports that the file configured by `SSL_CERT_FILE` cannot be found, set it to the certificate bundle installed with `certifi` for the current Git Bash session:

```bash
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
```

To save this setting in the Conda environment so it is restored whenever that environment is activated, run:

```bash
CERT_PATH="$(python -c 'import certifi; print(certifi.where())')"
conda env config vars set SSL_CERT_FILE="$CERT_PATH" -n semantic-rag
conda deactivate
conda activate semantic-rag
```

### No text was extracted from a PDF

The PDF may contain scanned page images rather than selectable text. Run OCR on the document first, then place the searchable PDF in `data/` and rebuild the index.

### Rebuild the vector index

If you want to recreate the local index manually, run:

```bash
python main.py --rebuild
```

### Hugging Face symlink warning on Windows

The warning about symlinks on Windows does not normally stop the model from downloading or running. It may cause the local model cache to use more disk space; it is not required to change Windows settings to use this project.
