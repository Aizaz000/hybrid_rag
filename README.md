# Hybrid RAG System

A simple procedural implementation of a Hybrid Retrieval-Augmented Generation (RAG) system using Python and Google's Gemini API.

The system supports TXT and PDF documents and allows users to continuously ask questions about their documents through a command-line interface.

## 1. Features

- Supports TXT and PDF documents.
- Extracts text from documents.
- Splits documents into overlapping chunks.
- Generates embeddings using Gemini.
- Performs semantic search using vector similarity.
- Performs keyword search using BM25.
- Combines retrieval results using Reciprocal Rank Fusion (RRF).
- Generates answers using Gemini.
- Supports continuous question-answering through the CLI.
- Does not require an external vector database.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Gemini API | Text generation |
| Gemini Embeddings | Vector embeddings |
| NumPy | Vector operations and cosine similarity |
| BM25 | Keyword retrieval |
| PyPDF | PDF text extraction |
| python-dotenv | Environment variable management |

## 3. Download the Project

First, install Git if it is not already installed.

Git download:
https://git-scm.com/downloads

Open a terminal and navigate to the directory where you want to place the project.

For example, on Windows:

```powershell
cd D:\Projects
```

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/hybrid-rag.git
```

Replace `YOUR_USERNAME` with the GitHub username that owns the repository.

Alternatively, you can:

1. Open the project's GitHub repository.
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the downloaded ZIP file into your desired directory.

## 4. Folder Structure

The project should have the following structure:

```text
hybrid-rag/
│
├── hybrid_rag.py
├── helper.py
├── .env
├── requirements.txt
└── README.md
```

## 5. Get a Gemini API Key

The project uses Google's Gemini API.

Follow these steps:

1. Open Google AI Studio:

   https://aistudio.google.com/

2. Sign in using your Google account.

3. Navigate to the API key section.

4. Create a new API key.

5. Copy the generated API key.

Now open the `.env` file in your project directory.

Add your API key:

```env
GEMINI_API_KEY=your_actual_api_key
```

The complete `.env` file should look like this:

```env
GEMINI_API_KEY=your_actual_api_key

GEMINI_MODEL=gemini-3.8-flash

GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

If a configured model is unavailable to your API account, replace its name with a currently supported model.

**Important:** Never upload your actual API key to a public GitHub repository.

## 6. Create a Virtual Environment

Open PowerShell or a terminal inside the project directory.

### Windows

Create the virtual environment:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can temporarily allow activation scripts in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Linux / macOS

Create the virtual environment:

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

## 7. Install Dependencies

Make sure your virtual environment is activated.

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install all required packages:

```bash
pip install -r requirements.txt
```

Wait for the installation to finish.

## 8. Run the Program

Execute:

```bash
python hybrid_rag.py
```

The program will ask you to provide the path of your document.

Supported formats:

- `.txt`
- `.pdf`

You can provide either an absolute or relative file path.

## 9. Sample Program Execution

```text
=======================================================
             HYBRID RAG SYSTEM
=======================================================

Enter the path of your TXT/PDF file: D:\Documents\AI.pdf

Loading document...
Document loaded successfully.

Splitting document into chunks...
Total chunks created: 42

Generating document embeddings...
Vector database created successfully.

Creating keyword index...
Keyword index created successfully.

=======================================================
DOCUMENT READY!
You can now ask questions about your document.
Type 'exit' or 'quit' to close the program.
=======================================================

Your question: What is Retrieval Augmented Generation?

Performing vector retrieval...
Performing keyword retrieval...
Combining retrieval results...
Building prompt...
Generating answer using Gemini...

=======================================================
ANSWER:
=======================================================

Retrieval-Augmented Generation (RAG) is a technique
that combines information retrieval with a generative
language model.

It retrieves relevant information from an external
knowledge source and provides that information to the
language model as context before generating an answer.

=======================================================

Your question: What are the advantages of RAG?

Performing vector retrieval...
Performing keyword retrieval...
Combining retrieval results...
Building prompt...
Generating answer using Gemini...

=======================================================
ANSWER:
=======================================================

RAG allows language models to access external
information, improving the relevance and grounding
of their responses.

=======================================================

Your question: exit

Exiting Hybrid RAG...
```

*The output above is illustrative. Actual answers and chunk counts depend on the document.*

## 10. How the Hybrid RAG System Works

### Step 1: Document Loading

The program accepts a TXT or PDF file and extracts its text.

### Step 2: Text Chunking

The extracted text is divided into smaller overlapping sections.

Default configuration:

- Chunk size: 180 words.
- Overlap: 40 words.

Overlap helps preserve context between neighboring chunks.

### Step 3: Embedding Generation

Gemini converts each chunk into a numerical vector called an embedding.

These embeddings represent the semantic meaning of the text.

### Step 4: Vector Retrieval

When a user asks a question, Gemini converts that question into an embedding.

NumPy calculates cosine similarity between the question embedding and document embeddings.

The most similar chunks are retrieved.

### Step 5: Keyword Retrieval

BM25 searches the document chunks for relevant keywords.

It assigns a relevance score to each chunk based on keyword matching and frequency.

### Step 6: Hybrid Retrieval

The results from vector retrieval and keyword retrieval are combined.

This implementation uses Reciprocal Rank Fusion (RRF).

RRF combines rankings instead of directly comparing the raw scores produced by two different retrieval methods.

The formula is:

RRF(d) = Σ 1 / (k + rank(d))

Where:

- d = retrieved document chunk.
- k = ranking constant (60 in this implementation).
- rank(d) = position of the chunk in a retrieval result.

A chunk appearing near the top of both retrieval results receives a higher combined score.

### Step 7: Prompt Building

The top five retrieved chunks are added to a prompt along with the user's question.

### Step 8: Answer Generation

The prompt is sent to Gemini, which generates an answer using the retrieved document context.

## 11. Important Notes

**1. API usage**

Gemini API calls are made when generating document embeddings, embedding user questions, and generating answers.

Large documents require more embedding requests and may take longer to process.

Check the current Gemini API pricing and usage limits:

https://ai.google.dev/gemini-api/docs/pricing

**2. In-memory storage**

The vector embeddings and keyword index are stored in RAM.

Every time you restart the program, the document must be processed and its embeddings generated again.

**3. PDF limitations**

PyPDF extracts text from PDFs. It does not perform OCR.

Scanned PDFs containing only images may not produce extractable text.

**4. Document size**

The implementation is intended for small and medium-sized documents.

Very large documents may require batching, persistent vector storage, and more advanced retrieval optimization.

**5. API key security**

Keep your `.env` file private. Do not commit it to GitHub.

You can create a `.gitignore` file containing:

```gitignore
.env
venv/
__pycache__/
*.pyc
```
