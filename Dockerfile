FROM python:3.12-slim

WORKDIR /app

# المكتبات الأول (علشان الـ cache بتاع Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# باقي الملفات (الكود + models/ + results/ + data/sample_inputs/)
COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0"]
