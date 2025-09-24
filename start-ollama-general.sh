#!/bin/bash
ollama serve &
PID=$!
sleep 5
ollama pull gemma3:1b
wait $PID
