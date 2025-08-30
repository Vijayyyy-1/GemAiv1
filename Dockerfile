# Use a slim Python image
FROM python:3.11-slim

# Install system dependencies for PyMuPDF, Selenium, Chrome
RUN apt-get update && apt-get install -y \
    build-essential \
    libmupdf-dev \
    wget unzip curl gnupg \
    libx11-dev libxext-dev libsm-dev libxrender-dev \
    chromium chromium-driver \
    && rm -rf /var/lib/apt/lists/*

# Set workdir
WORKDIR /app

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY backend ./backend
COPY frontend ./frontend

# Set environment variables for Flask
ENV PYTHONUNBUFFERED=1 \
    FLASK_ENV=production

# Expose Cloud Run port
EXPOSE 8080

# Start app with gunicorn (entrypoint = backend/app.py)
CMD exec gunicorn --chdir backend --bind :$PORT --workers 1 --threads 8 --timeout 0 app:app
