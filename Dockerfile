FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home --uid 10001 hireiq && mkdir -p /app/runtime && chown -R hireiq:hireiq /app/runtime
USER hireiq
EXPOSE 8000 8501
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
