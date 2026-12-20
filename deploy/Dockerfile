# Container for the Streamlit dashboard (Hugging Face Spaces, Docker SDK).
# Built from deploy/space_build/, which deploy/prepare_space.sh assembles.
FROM python:3.13-slim

# Spaces run the container as user 1000; the app writes audit rows and run files
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .

EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
