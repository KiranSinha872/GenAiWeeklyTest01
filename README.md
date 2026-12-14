# Classical Philosophy & Statecraft Text Explorer

Project 5 answers questions about governance, diplomacy and philosophy using the assigned 50-page compendium. Answers contain excerpts from retrieved passages and cite one-based PDF page numbers. When the retrieved material cannot answer a question, the function returns `{"answer": "[not found]", "sources": []}`.

## Run the project

Use Python 3.13. Save your instructor-provided copy of the assigned PDF to `data/arthashastra_and_gita_compendium_50p.pdf`. The assessment corpus carries a distribution restriction. The PDF, local index and model cache stay on the machine running the project.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Install a C++ compiler if the Python installer needs to build llama.cpp (on macOS, use Xcode Command Line Tools). Download the pinned local answer model once, approximately 1.1 GB. The first ingestion also downloads MiniLM weights, approximately 83 MB.

```bash
mkdir -p db
curl --fail --location --retry 2 \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -o db/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Model SHA-256: `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. After setup, retrieval and generation run locally without an API key. The optional `RAG_MODEL_PATH` environment variable points to an alternate location for the same model.

```bash
python -m rag.ingest
python -m rag.ask "What are the seven limbs of a sovereign state?"
python -m assessment.run
```

```python
from rag.ask import answer

result = answer("What are the seven limbs of a sovereign state?")
print(result["answer"], result["sources"])
```

## Architecture

1. **Ingest the assigned text.** `rag/ingest.py` checks the PDF fingerprint, then uses pypdf to read each physical page. It joins wrapped lines while preserving paragraph and list boundaries.
2. **Split within each page.** LangChain's recursive character splitter targets 1,100 characters with up to 160 characters of overlap. Each chunk receives a stable ID and a one-based source page.
3. **Embed and persist.** Chroma's ONNX implementation of all-MiniLM-L6-v2 generates 384-dimensional embeddings locally. ChromaDB stores vectors, passages and page metadata in `db/chroma/`. Repeating ingestion skips IDs already indexed and resumes after an interrupted batch.
4. **Retrieve.** `rag/ask.py` reopens the collection, embeds the question and retrieves the six nearest chunks using cosine distance. A missing or incomplete index raises an operational error.
5. **Generate and verify.** Qwen2.5-1.5B-Instruct runs locally through llama.cpp. It considers chunks with cosine distance at most 0.65 and within 0.12 of the nearest hit. It selects one answer-bearing passage by ID, or returns zero when evidence is insufficient. Numbered lists stay with their introduction. Python validates the ID, copies the passage and attaches its stored page. An abstention, an invalid ID or no sufficiently close chunk yields the exact fallback. A question that needs evidence spread across several passages can also produce an abstention. Model and index errors surface separately. The distance threshold can miss a heavily paraphrased question, and passage selection can still select a related passage, so citations matter.

The separate ingestion and question-answering modules follow the course repository's [ingest.py](https://github.com/provks/GenAI/blob/78c8d10fcb0990d4f7526b56e6db44ce4aac727c/rag/ingest.py) and [ask.py](https://github.com/provks/GenAI/blob/78c8d10fcb0990d4f7526b56e6db44ce4aac727c/rag/ask.py). This version uses local embeddings, persistent chunk IDs and verified excerpts to meet the assessment requirements.

## Assessment

The five questions and PDF-derived expectations live in [assessment/questions.json](assessment/questions.json). The runner calls the same public `answer` function for every question. It checks required names or phrases and page citations for supported answers, and exact answer text plus an empty source list for missing answers. The retrieval and generation code never reads the assessment file.

### Recorded execution

The run indexed 50 pages into 99 chunks. A second ingestion reused all 99 embeddings. The local model and ChromaDB produced the following results.

#### Q1. According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?

**Expected** — Swamin (ruler), Amatya (ministers and high officials), Janapada (territory and settled population), Durga (fortified capital and strongholds), Kosha (treasury and reserves), Danda or Bala (army and coercive authority), and Mitra (foreign ally).

**Generated** — According to the Saptanga theory expounded in this compendium, a sovereign state is constituted by seven interdependent organic limbs (Prakritis): 1. Swamin (The Sovereign Ruler or King) 2. Amatya (The Council of Ministers and High Officials) 3. Janapada (The Territory and its Settled Population) 4. Durga (The Fortified Capital and Defensive Strongholds) 5. Kosha (The Royal Treasury and Financial Reserves) 6. Danda or Bala (The Standing Army and Coercive Authority) 7. Mitra (The Steadfast Foreign Ally)

**Source** — PDF page 8.

#### Q2. In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?

**Expected** — [not found]

**Generated** — [not found]

**Sources** — `[]`.

#### Q3. How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?

**Expected** — Three categories. Nisrishtarthah is the plenipotentiary ambassador, Parimitarthah the envoy extraordinary, and Shasanaharah the royal messenger or bearer of dispatches.

**Generated** — In diplomatic missions, envoys (Dutas) are classified into exactly three distinct categories based on their level of authority: 1. Nisrishtarthah: A Plenipotentiary Ambassador endowed with full ministerial qualifications and discretionary authority to negotiate treaties. 2. Parimitarthah: An Envoy Extraordinary entrusted with a strictly limited, predefined mission. 3. Shasanaharah: A Royal Messenger or Bearer of Dispatches authorized only to deliver written decrees.

**Source** — PDF page 19.

#### Q4. What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?

**Expected** — Like a tortoise drawing its head and limbs inside its protective shell.

**Generated** — In Chapter 2 of the philosophical dialogue, the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell.

**Source** — PDF page 36.

#### Q5. Which political coalition won the 2024 Indian General Election?

**Expected** — [not found]

**Generated** — [not found]

**Sources** — `[]`.

### Execution output

![Captured assessment output for all five questions](outputs/execution.png)

The [machine-readable run](outputs/results.json) includes each check result. The [portal text](outputs/portal.txt) follows the form’s Q1–Q7 order.
