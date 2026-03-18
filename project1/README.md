# Project 1 - Football Rules RAG

This project creates a simple RAG assistant for football rules using:

- PDF loading (`regras_futebol.pdf`)
- text chunking
- OpenAI embeddings
- Chroma vector database
- OpenAI chat model for final answers

## 1) Setup

Inside `project1`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 2) Configure API key

Copy env template and set your key:

```bash
cp .env.example .env
```

Then edit `.env` and set `OPENAI_API_KEY`.

## 3) Run

Interactive chat:

```bash
python3 rag_futebol.py
```

Single question:

```bash
python3 rag_futebol.py --question "Qual e o numero minimo de jogadores?"
```

Rebuild vector store:

```bash
python3 rag_futebol.py --rebuild
```

Change model:

```bash
python3 rag_futebol.py --model gpt-4o-mini
```

## Notes

- Never hardcode API keys in source code.
- First run may take longer because embeddings are created and stored in `.chroma_futebol`.
