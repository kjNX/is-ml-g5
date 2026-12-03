FROM python:3.13-slim
# libgomp: la necesitan LightGBM y XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=5000
EXPOSE 5000
CMD gunicorn -w 2 --timeout 120 -b 0.0.0.0:${PORT} app:app
