#!/bin/bash
ollama serve &
PID=$!
sleep 30
ollama pull embeddinggemma:300m
wait $PID
