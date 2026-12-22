FROM vllm/vllm-openai:v0.35.0
COPY main.py run.sh evaluate.py agent.py agent_baseline.py model_trace.py /algo/
ENTRYPOINT ["python3", "/algo/main.py"]
