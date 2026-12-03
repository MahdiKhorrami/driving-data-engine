FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements/api.lock /app/requirements/api.lock
RUN python -m pip install --no-cache-dir -r requirements/api.lock
COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
RUN python -m pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 10001 dde \
    && mkdir -p /app/runs /app/data \
    && chown -R dde:dde /app/runs /app/data
USER dde
ENTRYPOINT ["python", "-m", "dde"]
CMD ["doctor"]
