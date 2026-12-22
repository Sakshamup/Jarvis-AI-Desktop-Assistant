# Jarvis AI – Intelligent Desktop Voice Assistant

An AI-powered desktop assistant built with Python, FastAPI, and modern AI technologies. Jarvis combines voice interaction, natural language understanding, desktop automation, and visual awareness to help users interact with their computers more naturally.

## ✨ Features

- **Voice Interaction:** Speech-to-text using Faster-Whisper and text-to-speech using Edge TTS.
- **Wake Word Detection:** Activate Jarvis through OpenWakeWord while the application is running.
- **Multi-Level AI Intelligence:** Four-tier NLU pipeline using:
  - Regex-based intent detection
  - Scikit-learn intent classification
  - Groq-powered LLM processing
  - Local Qwen model fallback
- **Desktop Automation:** Perform supported desktop actions through an MCP-based automation server, with explicit user confirmation before each action.
- **Screen Awareness:** Analyze screen content using OCR and vision models, with permission required before each capture.
- **YouTube Automation:** Interact with YouTube through voice or text commands.
- **Web & Maps Assistance:** Access web-related and map-based functionality.
- **Modern Interface:** A web-based interface built using HTML, CSS, and JavaScript.

## 🧠 AI Architecture

Jarvis uses a multi-layer approach to understand and process user requests.

```text
              User Voice / Text
                     |
                     v
             Input Processing
                     |
                     v
              Intent Detection
                     |
          +----------+----------+
          |          |          |
         Regex   Scikit-learn   |
          |          |          |
          +----------+----------+
                     |
                     v
              Groq AI (LLM)
                     |
              Local Qwen Fallback
                     |
                     v
             Action Processing
                     |
          +----------+----------+
          |          |          |
        Desktop    YouTube    Web / Maps
       Automation
                     |
                     v
               User Response
```
## 📸 Screenshots

### Jarvis Main Interface

![Jarvis Main Interface](screenshots/jarvis-main.png)

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| AI / LLM | Groq API, Qwen |
| NLP | Regex, Scikit-learn |
| Speech Recognition | Faster-Whisper |
| Wake Word | OpenWakeWord |
| Text-to-Speech | Edge TTS |
| Desktop Automation | MCP |
| Computer Vision | OpenCV, Florence-2 |
| OCR | RapidOCR, ONNX Runtime |

## 📁 Project Structure

```text
Jarvis/
├── backend/                 # FastAPI backend and AI logic
├── frontend/                # Web-based user interface
├── mcp_servers/             # MCP desktop automation
├── data/                    # Application data and intent model
├── stage7_vision_benchmark/ # Vision-related experiments
├── keywords.txt             # Wake-word configuration
├── requirements.txt         # Python dependencies
└── .gitignore               # Excluded files and directories
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Sakshamup/Jarvis-AI-Desktop-Assistant.git
cd Jarvis-AI-Desktop-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add the API credentials required by your configuration.

**Never upload your `.env` file or expose API keys publicly.**

### 5. Start the application

Run the backend using the startup command configured in your project. The frontend is available through the application interface.

> Note: Additional model files and configuration may be required depending on the enabled features.

## 🔐 Privacy & Permissions

- Desktop actions require explicit user confirmation.
- Screen capture requires user permission before each capture.
- Screen awareness is designed to process captures in memory rather than save or upload screenshots.
- API credentials and local model files are excluded from the public repository.

## 🎯 Project Goal

The goal of Jarvis is to build a practical AI desktop assistant that combines natural language understanding, voice interaction, computer automation, and visual intelligence in one application.

## 👨‍💻 Developer

**Saksham Upadhyay**

GitHub: [@Sakshamup](https://github.com/Sakshamup)

## ⭐ Support

If you find this project interesting, consider giving the repository a star!

---

*Built with Python, AI, and a passion for intelligent automation.*
