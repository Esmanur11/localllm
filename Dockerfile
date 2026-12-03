# Image for the Gradio app. The model server (Ollama) runs outside the
# container: natively on the host, so it can use the GPU / Apple Metal.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first, so this layer is cached between builds
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Gradio listens on 7860; 0.0.0.0 makes it reachable from outside the container
ENV GRADIO_SERVER_NAME=0.0.0.0
# Show print() / log output immediately in "docker logs"
ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["python", "app.py"]
