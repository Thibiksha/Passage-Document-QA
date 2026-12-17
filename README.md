# Passage – AI-Powered Document Question Answering System

Passage is an AI-powered document question-answering application that allows users to upload PDF documents and ask questions based on their content. It uses Retrieval-Augmented Generation (RAG) techniques to retrieve relevant information and generate context-aware answers with source references.

## Features

- **PDF Upload:** Upload and process PDF documents.
- **Document Question Answering:** Ask questions based on uploaded documents.
- **Retrieval-Augmented Generation (RAG):** Combines document retrieval with AI-generated answers.
- **Hybrid Search:** Uses BM25 and TF-IDF retrieval techniques.
- **Semantic Search:** Optional embedding-based document retrieval.
- **Reranking:** Uses Reciprocal Rank Fusion (RRF) and Maximal Marginal Relevance (MMR).
- **Source Citations:** Displays relevant document references and page numbers.
- **Multilingual Support:** Supports multilingual document retrieval, including Tamil.
- **Interactive Interface:** Built with Streamlit for a user-friendly experience.

## Technologies Used

- Python
- Streamlit
- Retrieval-Augmented Generation (RAG)
- BM25
- TF-IDF
- Scikit-learn
- Sentence Transformers
- PyPDF

## Project Structure

```text
Passage/
│
├── app.py
├── requirements.txt
├── README.md
│
└── backend/
    ├── __init__.py
    ├── models.py
    ├── chunking.py
    ├── document_loader.py
    └── retrieval.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Passage-Document-QA.git
```

### 2. Navigate to the Project Folder

```bash
cd Passage-Document-QA
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## How It Works

1. Upload a PDF document.
2. Passage extracts the document text.
3. The extracted text is divided into smaller chunks.
4. The retrieval system indexes the chunks.
5. Enter a question related to the document.
6. Passage retrieves relevant information.
7. The system generates an answer and displays supporting source references.

## Application Workflow

```text
PDF Upload
    ↓
Text Extraction
    ↓
Text Chunking
    ↓
Document Indexing
    ↓
Information Retrieval
    ↓
Answer Generation
    ↓
Source Citations
```

## Use Cases

- Academic document analysis
- Research paper understanding
- Study material question answering
- PDF-based information retrieval
- Document research assistance

## Future Enhancements

- Support for additional document formats.
- Improved multilingual question answering.
- Enhanced conversational memory.
- Advanced semantic retrieval.
- User authentication and document history.

## Author

**Thibiksha G.**

GitHub: https://github.com/Thibiksha

## License

This project is intended for educational and learning purposes.
