#!/bin/bash
ollama serve &
PID=$!
sleep 30
ollama pull gemma3:1b
wait $PID
