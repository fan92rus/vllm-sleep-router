FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=docker:24-cli /usr/local/bin/docker /usr/local/bin/docker
COPY cli-plugins/docker-compose /usr/local/lib/docker/cli-plugins/docker-compose
COPY router.py .
COPY models.d/ models.d/
CMD ["python", "router.py"]
