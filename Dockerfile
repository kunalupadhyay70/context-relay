FROM python:3.12-slim

WORKDIR /app

# Copy only the package metadata and source — no venv, no secrets.
COPY pyproject.toml .
COPY relay/ relay/

# Install only the dependencies declared in pyproject.toml. Nothing from the
# local virtual environment leaks into the image.
RUN pip install --no-cache-dir . && rm -rf /app/build

# Public demo default: per-session in-memory DB, hosted cloud providers only.
# Set to false locally to also expose ollama and mock.
ENV RELAY_PUBLIC=true

EXPOSE 8501

CMD ["sh", "-c", "streamlit run relay/app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-8501}"]
