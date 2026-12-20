FROM python:3.12-slim
WORKDIR /app
COPY dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl && useradd --create-home app
USER app
WORKDIR /home/app
ENV PYTHONUNBUFFERED=1 OLLAMA_HOST=http://host.docker.internal:11434
ENTRYPOINT ["lfm-raf", "--no-deep-router"]
CMD ["--model", "lfm3:1.7b-qad-q4_0"]
