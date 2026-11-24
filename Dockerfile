FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

COPY --chown=user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user config.py data_vault.py risk_engine.py strategies.py research_lab.py portfolio.py notifier.py bot.py server.py research_results.json /app/
COPY --chown=user static /app/static
COPY --chown=user data /app/data

EXPOSE 7860

CMD ["python", "bot.py"]
