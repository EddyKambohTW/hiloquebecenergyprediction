# Use an official Python runtime as a parent image
# Version pinned to match pyproject.toml's requires-python (~=3.12.0)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file and install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy the entire project code into the container (.dockerignore keeps this lean)
COPY . .

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Default command (can be overridden when running the container)
CMD ["python", "-m", "hilo_quebec_energy_prediction.modeling.train"]
