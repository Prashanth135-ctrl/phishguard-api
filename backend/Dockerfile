# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

# Set work directory
WORKDIR /app

# Install system dependencies required for Playwright and ML libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    curl \
    libglib2.0-0 \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libdbus-1-3 \
    libxcb1 \
    libxkbcommon0 \
    libx11-6 \
    libxcomposite1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libpango-1.0-0 \
    libcairo2 \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU first to save massive amounts of space and memory (Crucial for Render deployments)
RUN pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu

# Copy requirements and install remaining dependencies
COPY requirements.txt /app/
# Filter out torch and torchvision from requirements since we installed CPU versions
RUN grep -v "torch==" requirements.txt | grep -v "torchvision==" > req_filtered.txt && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r req_filtered.txt

# Install Playwright browser for CNN screenshots
RUN playwright install chromium

# Copy project files
COPY . /app/

# Create necessary directories for models and logs and set permissions
RUN mkdir -p /app/data /app/logs /app/bert_weights /app/gnn /app/cnn && \
    chmod -R 777 /app/data /app/logs /app/bert_weights

# Expose port
EXPOSE 8000

# Command to run on start
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
