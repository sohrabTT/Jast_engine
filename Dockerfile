FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY src/ ./src/
COPY configs/ ./configs/

# Install package
RUN pip install --no-cache-dir -e .

# Expose API port
EXPOSE 8080

# Default command: start API server
CMD ["python", "-m", "jast.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
