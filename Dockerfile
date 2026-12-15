
FROM python:3.11-slim

WORKDIR /app

<<<<<<< HEAD
# Instalacja uv
RUN pip install --no-cache-dir uv

# Kopiowanie zależności
COPY requirements.txt .

# Instalacja bibliotek
RUN uv pip install --system --no-cache -r requirements.txt

# Instalacja Ruff
RUN uv pip install --system ruff

# Kopiowanie plików projektu
=======
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

>>>>>>> 0ea1da7c8bb39703163de57b37fd8f00013aab18
COPY data_prep.py .
COPY train.py .
COPY evaluate.py .
COPY .env.example .

<<<<<<< HEAD
# Kopiowanie testów i danych
COPY tests/ ./tests/
RUN mkdir -p data
RUN mkdir -p models

=======
>>>>>>> 0ea1da7c8bb39703163de57b37fd8f00013aab18
CMD ["python", "train.py"]