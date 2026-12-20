FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY geoask ./geoask
COPY corpus ./corpus
COPY ui.py .
EXPOSE 8000 8501
CMD ["uvicorn", "geoask.api:app", "--host", "0.0.0.0", "--port", "8000"]
