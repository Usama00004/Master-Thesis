# LLM Agents and their Ability to Support Feature Construction in Data Mining Tasks 

## Overview
   
This repository contains the source code, documentation, and resources developed as part of my Master's thesis. The project focuses on implementing, evaluating, and documenting the proposed methodology and experimental results.

![Project Architecture](https://github.com/Usama00004/Master-Thesis/blob/main/Images/Project%20Architecture%20Diagram.png)

## Features

- Data preprocessing
- Model implementation   
- Training and evaluation  
- Performance analysis 
- Result visualization
- LLM-based feature construction
- Agent-based feature engineering
- Local LLM inference using Ollama

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PyTorch / TensorFlow (if applicable)
- N8N
- Ollama – for running Large Language Models locally
- Llama 3.1 – local LLM used for agent-based feature construction

## LLM and Agent Infrastructure

The project uses **Ollama** to run Large Language Models locally. Ollama provides the local inference infrastructure through which the LLM agents interact with the data mining and feature construction workflow.

The current implementation uses **Llama 3.1 (8B)** as the local language model. This allows the experiments to perform LLM-based feature construction without requiring the model to be hosted through an external cloud API.

The general workflow is:

```text
Data
  │
  ▼
Data Preprocessing
  │
  ▼
LLM Agent
  │
  ▼
Ollama
  │
  ▼
Llama 3.1 (8B)
  │
  ▼
Generated Features / Feature Construction
  │
  ▼
Machine Learning Model
  │
  ▼
Evaluation & Performance Analysis
