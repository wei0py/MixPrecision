FROM vllm/vllm-openai:v0.35.0
COPY start.sh runtime.py main.py run.sh evaluate.py runner.py preflight.py inventory.py smoke.jsonl /algo/
ENTRYPOINT ["python3", "/algo/main.py"]
