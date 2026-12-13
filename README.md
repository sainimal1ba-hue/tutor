# tutor

An AI study companion I built from scratch to learn how RAG actually works: upload a PDF, ask questions, get answers grounded in your own notes. No LangChain, no LlamaIndex. The chunking, embedding, indexing, retrieval and prompt assembly are plain Python, written by hand, because I wanted to understand every stage instead of importing a framework around it.

[![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/retrieval-FAISS-4527a4)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<!-- Demo GIF goes here once recorded (upload a PDF, ask one question, show the answer):
![demo](docs/demo.gif)
-->

## Why I built this

I'm a third-semester engineering student and almost all my study material lives in 100-page PDFs. Ctrl+F is useless unless you already know the exact word, and a plain chatbot answers with zero connection to my actual notes.

There was a second reason. Every RAG tutorial I found was "pip install langchain and call these five functions". That teaches you the five functions, not the retrieval. My first version here chunked the PDF page by page, and retrieval was garbage: a concept that crossed a page boundary never got found whole. That failure is what actually taught me why chunk overlap exists, and it's why this repo has no framework in it.

## How it works

```text
        upload PDF
            |
            v
   extract text per page          pypdf, blank pages become ""
            |
            v
   split into 200-word chunks     40 words of overlap between neighbours
            |
            v
   embed every chunk              all-MiniLM-L6-v2 (384 dims)
            |
            v
   build a FAISS index            IndexFlatL2, exact search
            |
            v
        you ask a question
            |
            v
   embed question, find top-3     keep only chunks with L2 distance <= 1.2
            |
            v
   one grounded prompt            rules + retrieved chunks + question
            |
            v
   Gemini answers                 using only that context
```

The model never sees the whole PDF, only the few chunks that matched the question. That is the entire trick, and it's what keeps the answers tied to the document.

| Endpoint | Method | What it does |
| --- | --- | --- |
| `/` | GET | serves the built-in web page |
| `/run` | POST | upload a PDF; it gets extracted, chunked, embedded and indexed |
| `/ask?question1=...` | POST | retrieves matching chunks and generates the answer |

## Quickstart

Python 3.10 or newer.

```bash
git clone https://github.com/sainimal1ba-hue/tutor.git
cd tutor
pip install -r requirements.txt
cp .env.example .env        # paste your Gemini key inside
uvicorn app:app --reload
```

A free key takes about a minute at [aistudio.google.com/apikey](https://aistudio.google.com/apikey). On first run the embedding model (~90 MB) downloads into `model_cache/`.

Then open http://127.0.0.1:8000, upload a PDF, and ask it something only your PDF can answer.

## Example

Against my DBMS notes (38 pages). Short version here, [full transcript with the exact prompt in docs/](docs/example-session.md):

```text
you:    what is a candidate key
tutor:  A candidate key is a minimal set of attributes that uniquely
        identifies every tuple in a relation. Any one of them can be
        chosen as the primary key...
        [from 3 chunks, distances 0.71 / 0.83 / 0.97]

you:    who won the 2022 world cup
tutor:  No relevant information found
```

The second answer is the important one. When nothing clears the distance cutoff, tutor refuses instead of letting the model improvise. A study tool that makes things up is worse than no tool at all.

## Design decisions

The longer write-up lives in [docs/design-decisions.md](docs/design-decisions.md). Short version:

- **200-word chunks, 40-word overlap.** A chunk this size is usually about one idea. The overlap means a concept sitting on a chunk boundary still lands fully inside at least one chunk.
- **Top-3 with a hard cutoff at L2 distance 1.2.** MiniLM embeddings are normalized, so L2 distance runs from 0 (identical) to 2 (opposite), and 1.2 works out to cosine similarity of about 0.28. Past that, a chunk is mostly noise, so it gets dropped instead of diluting the context.
- **`k = min(k, len(chunks))`.** Ask FAISS for more neighbours than exist and it returns -1, which Python reads as "last element". That silently duplicated a chunk into my prompts until I caught it. One line of prevention.
- **IndexFlatL2, in RAM, one PDF at a time.** For a few hundred chunks, exact brute-force search is instant and has nothing to tune. This is a study tool: you upload the PDF you're revising and ask away. Multi-PDF support is on the roadmap.
- **No framework.** LangChain would have shipped this in a weekend. It would also have hidden exactly the parts I built this to learn.

## What this is not

- Not a LangChain or LlamaIndex wrapper
- Not a production vector database. Flat index, in RAM, no persistence
- Not a chatbot. No conversation memory, every question stands alone
- Not a frontend project. The page is deliberately bare, the pipeline is the point

## Repo tour

- `app.py` - the whole backend: extraction, chunking, embeddings, index, retrieval, prompt, two endpoints
- `frontend.html` - one page, vanilla JS, no CSS framework
- `docs/` - design notes and an example session
- `requirements.txt`, `.env.example`, `LICENSE`, `.gitignore` - the boring but necessary parts

## Roadmap

- [ ] Hosted demo
- [ ] Show the retrieved chunks under each answer in the UI (the API already returns them, the page just doesn't render them yet)
- [ ] A small eval: 20 questions against a known PDF, published hit-rate
- [ ] Multi-PDF library
- [ ] Optional local model (llama 3.2) instead of the Gemini call

## Author

Sainimal G E - [GitHub](https://github.com/sainimal1ba-hue) | [LeetCode](https://leetcode.com/u/SainimalGE/)

## License

[MIT](LICENSE)
