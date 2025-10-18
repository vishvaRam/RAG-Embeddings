FROM python:3.11.14-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r requirements.txt

ENV ELASTICSEARCH_PORT=9200
ENV ELASTICSEARCH_HOST="localhost"
ENV INDEX_NAME="documents"

CMD ["python", "emb.py"]