FROM python:3.9

WORKDIR /app

# Install build dependencies and curl for healthcheck
RUN apt-get update && apt-get install -y build-essential curl && rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -m nltk.downloader stopwords wordnet omw-1.4

COPY src/ ./src/
COPY app.py .

COPY entrypoint.sh .
RUN sed -i 's/\r$//' entrypoint.sh && chmod +x entrypoint.sh

# Create output directory
RUN mkdir -p output data

EXPOSE 8501

ENTRYPOINT ["./entrypoint.sh"]
