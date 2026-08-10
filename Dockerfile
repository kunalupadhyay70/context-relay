FROM python:3.12-slim

WORKDIR /app

# Copy only the package metadata and source — no venv, no secrets.
COPY pyproject.toml .
COPY relay/ relay/

# Install declared dependencies only. pyproject.toml lists exactly four:
# anthropic, google-genai, streamlit, pyyaml. Nothing from the local venv
# leaks in.
RUN pip install --no-cache-dir . && rm -rf /app/build

# Public demo default: per-session in-memory DB, mock provider only.
# Override with -e RELAY_PUBLIC=false to enable live providers locally.
ENV RELAY_PUBLIC=true

EXPOSE 8501

CMD ["streamlit", "run", "relay/app.py", \
     "--server.headless=true", \
     "--server.address=0.0.0.0", \
     "--server.port=8501"]
