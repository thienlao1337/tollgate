FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 tollgate
COPY --from=build /install /usr/local
USER tollgate
WORKDIR /home/tollgate
ENV PORT=8080 TOLLGATE_CONFIG=/etc/tollgate/config.yaml
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/healthz' % __import__('os').environ.get('PORT', '8080')).status == 200 else 1)"
CMD ["python", "-m", "tollgate"]
