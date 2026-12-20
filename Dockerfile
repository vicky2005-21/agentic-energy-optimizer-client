# Energy Scheduling Assistant: one container with the full web application.
#   docker compose up --build        ->  http://localhost:8501
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ENERGY_APP_DB=/app/data/app/energy_assistant.db

RUN useradd -m -u 1000 app
WORKDIR /app

COPY deploy/requirements.txt requirements.txt
RUN pip install -r requirements.txt

COPY --chown=app:app . .
RUN mkdir -p /app/data/app && chown -R app:app /app/data /app/outputs

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:' + __import__('os').environ.get('PORT','8501') + '/_stcore/health', timeout=4).status == 200 else 1)"

# Starts as root only to fix the data folder's owner, then runs the app as user "app".
# Uses $PORT when the hosting platform sets it, otherwise 8501.
ENTRYPOINT ["/app/deploy/entrypoint.sh"]
