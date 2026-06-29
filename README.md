# Emotional Support Bot

## Overview

Emotional Support Bot is a Python voice-based emotion support prototype. The user speaks into the microphone, and the program records the audio, transcribes the speech into text, analyzes emotion from both the words and the voice, measures speech patterns, and then generates a supportive response using a local LLM through Ollama.

The project is not a therapist, doctor, or crisis service. It is a research/prototype tool for exploring how speech-to-text, emotion classification, speech analysis, local LLMs, memory, and text-to-speech can work together in a supportive conversation system.

## Main Features

- Records microphone audio
- Transcribes speech using faster-whisper
- Detects text emotion using a GoEmotions-based RoBERTa model
- Detects voice emotion using a Wav2Vec2 audio emotion model
- Measures speech patterns such as speaking time, pace, and energy
- Generates dynamic supportive responses using Ollama
- Keeps short-term session memory while the program is running
- Saves feedback for future RAG/memory experiments
- Optionally reads the response out loud using Piper text-to-speech

## Requirements

- Python
- Git
- Ollama
- A working microphone
- Project dependencies from `requirements.txt`

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Miguel-Angel-Acevedo/Emotional-Support-Bot.git
```

### 2. Go into the project folder

```bash
cd Emotional-Support-Bot
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install the required Python packages

```bash
pip install -r requirements.txt
```

### 6. Install Ollama

Download Ollama from:

https://ollama.com

### 7. Download the local LLM model

```bash
ollama pull llama3.2:1b
```

### 8. Make sure Ollama is running

Usually opening the Ollama app is enough. If needed, run:

```bash
ollama serve
```

If it says the port is already in use, that usually means Ollama is already running.

## Optional Text-To-Speech Setup

The project can speak the response out loud using Piper.

Download the Piper voice model:

```bash
python -m piper.download_voices --data-dir data/piper_voices en_US-lessac-medium
```

If you do not want spoken responses, open `modules/settings.py` and set:

```python
ENABLE_VOICE_REPLY = False
```

## Run The Program

From the project folder, with the virtual environment activated, run:

```bash
python main.py
```

## How To Use

1. Press Enter to start recording.
2. Speak naturally.
3. Press Enter again when you are done speaking.
4. The program will transcribe your speech, analyze emotion, generate a response, and optionally read it out loud.
5. After the response, you can give feedback.
6. Type `q` and press Enter to quit.

## Project Flow

1. Record audio from the microphone
2. Save the recording as a WAV file
3. Convert speech to text
4. Analyze text emotion
5. Analyze voice emotion
6. Measure speech patterns
7. Build a prompt using the transcript, emotion results, speech patterns, and session memory
8. Send the prompt to a local LLM through Ollama
9. Print the supportive response
10. Optionally read the response out loud with Piper
11. Save user feedback for future memory/RAG improvements

## Notes

This project is meant for research and learning. It should not be used as a replacement for professional mental health care, emergency support, or crisis services.
