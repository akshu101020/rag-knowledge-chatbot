FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_chatbot ./rag_chatbot
COPY sample_docs ./sample_docs

RUN useradd --create-home appuser && mkdir -p /app/data && chown appuser /app/data
USER appuser

ENV RAG_DATA_DIR=/app/data
VOLUME ["/app/data"]
EXPOSE 8000
CMD ["uvicorn", "rag_chatbot.api:app", "--host", "0.0.0.0", "--port", "8000"]
