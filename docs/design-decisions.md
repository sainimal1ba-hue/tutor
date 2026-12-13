# Design decisions

Why tutor is built the way it is. I wrote these notes while cleaning up the code, partly for anyone reading the repo, and partly because these are exactly the questions I'd expect to get in an interview. Writing them down properly is how I check that I actually know the answers and not just the vocabulary.

## Why no LangChain

Every RAG tutorial I found starts with `pip install langchain` and ends with five function calls. That teaches you the five calls. When retrieval returns the wrong chunk, you end up debugging someone else's abstractions instead of your own bug.

Writing the pipeline by hand meant every decision was mine: chunk size, overlap, how many chunks to retrieve, what counts as close enough, what the prompt looks like. Each of those decisions failed at least once while I was building this, and each failure taught me more than the tutorial would have.

## Chunking: 200 words, 40 of overlap

The extractor hands me the whole PDF as one long string. For retrieval you need pieces small enough that "this chunk is about the question" is a meaningful judgement, but big enough to actually contain an answer.

I settled on 200 words after trying 100 (answers got cut off mid-sentence) and 400 (chunks covered two topics at once and retrieval got fuzzy).

The first version had no overlap, and it had a very specific failure: a definition that started near the end of one chunk finished inside the next one, so neither chunk contained the full definition, and retrieval could only ever return half of it. The fix is to overlap neighbouring chunks:

- step size = 200 - 40 = 160 words between chunk starts
- anything shorter than 40 words that straddles a boundary is guaranteed to sit fully inside at least one chunk

Chunking splits on words, not characters, because slicing mid-word produces garbage embeddings for the first and last word of a chunk.

## Embeddings: all-MiniLM-L6-v2

A small sentence embedding model: 22M parameters, 384-dimensional vectors, runs comfortably on CPU. It is not state of the art on any benchmark, but for "which paragraph of a 38-page PDF is closest to this question" it is more than good enough, and it embeds an entire chapter in a second or two on a laptop.

One property of this model matters a lot later: it outputs normalized vectors (length 1). That is what makes the distance threshold in retrieval predictable.

## Index: FAISS IndexFlatL2

The flat index does exact brute-force nearest neighbour search. For a few hundred chunks that is effectively instant, and exact means no training step, no parameters, nothing to tune. Approximate indexes (IVF, HNSW) earn their complexity at millions of vectors, not here.

Two things FAISS taught me the hard way:

1. It only accepts float32. sentence-transformers hands out float64, and FAISS just refuses until you cast. Hence the `astype("float32")` in `create_faiss_index`.
2. Asking for more neighbours than the index contains returns -1 for the missing slots. In Python -1 is a valid index (last element), so my code quietly read the last chunk again and duplicated it into the context. The cap `k = min(k, len(final_chunks))` is one line that kills a very confusing bug.

## Retrieval: top-3, L2 distance cutoff 1.2

The question is embedded with the same model, then FAISS returns the 3 nearest chunks.

Because the model normalizes its outputs, L2 distance between two embeddings always lands between 0 (identical direction) and 2 (opposite). The conversion is `L2 = sqrt(2 - 2 * cosine_similarity)`, so a cutoff of 1.2 works out to cosine similarity of about 0.28. Anything below that is usually not about the question at all, it just dilutes the context handed to the model.

So: take the top 3, keep only those within distance 1.2, and if that leaves nothing, refuse ("No relevant information found") instead of passing weak chunks and hoping. A retrieval step that can say "nothing here" is worth more than one that always returns something.

Why 3 and not 5 or 10: every extra chunk is more text the model reads past, and for definition-style questions the answer is nearly always inside the single best chunk. Five or more mostly added noise in my testing.

## The prompt

One prompt, assembled from a fixed list of rules plus the retrieved chunks:

- act as a study companion, nothing else
- answer only from the provided context
- if the context doesn't contain the answer, say exactly that instead of guessing

Chunks are joined with a visible separator (`XXXX---------------XXXX`) so the model treats them as separate passages rather than one continuous text. The jailbreak lines are there because a tool that answers only from your PDF is also a tool someone will try to talk out of that rule.

## What I'd do differently

- **Scanned PDFs.** `pypdf` extracts nothing from image-only pages and the user currently gets a generic message. Detecting "extracted text is empty" and saying "this looks like a scanned PDF" is a small fix on the todo list.
- **One index in memory.** `final_chunks` and `final_index` are module-level globals, so two users (or two PDFs in a row) walk over each other. Fine for a personal tool, wrong for anything shared. The fix is a session-scoped index or a real vector store, and it's a fun next step.
- **No upload size cap.** A huge PDF blocks the single worker while it chunks and embeds.
- **The eval gap.** "It works" is currently measured by me trying questions. A 20-question set against a known PDF with a measured hit-rate would turn that into a number, which is the next item on the roadmap.
