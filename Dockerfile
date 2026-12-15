
FROM python:3.11-slim

WORKDIR /app

# Instalacja uv
RUN pip install --no-cache-dir uv

# Kopiowanie zależności
COPY requirements.txt .

# Instalacja bibliotek
RUN uv pip install --system --no-cache -r requirements.txt

# Instalacja Ruff
RUN uv pip install --system ruff

# Kopiowanie plików projektu
COPY data_prep.py .
COPY train.py .
COPY evaluate.py .
COPY .env.example .

# Kopiowanie testów i danych
COPY tests/ ./tests/
COPY data/ ./data/
COPY models/ ./models/

CMD ["python", "train.py"]
