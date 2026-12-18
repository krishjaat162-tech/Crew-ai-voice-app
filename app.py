import os
import tempfile
import streamlit as st
from gtts import gTTS
import speech_recognition as sr
from crewai import Agent, Task, Crew, LLM

# 1. Configure Streamlit Page
st.set_page_config(page_title="Free Voice AI Assistant (CrewAI + Google TTS", page_icon="🎙️")
st.title("Voice-Enabled CrewAI Assistant")
st.markdown("Powered by **CrewAI**, **Ollama (Local Open-Source LLM)**, **SpeechRecognition**, and **Google TTS** — zero OpenAI API costs!")

# 2. Sidebar for Model Selection (Free Local Ollama or Free Tier Gemini)
with st.sidebar:
    st.header("Free LLM Settings")
    provider = st.selectbox("Choose Free LLM Provider", ["Ollama (100% Local & Free)", "Google Gemini (Free Tier API)"])

    if provider == "Ollama (100% Local & Free)":
        model_name = st.text_input("Ollama Model", value="ollama/llama3.2")
        st.info("Ensure Ollama is running locally (e.g., 'ollama run llama3.2').")
    else:
        api_key = st.text_input("Gemini API Key", type="password")
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            model_name = st.text_input("Gemini Model", value="gemini/gemini-2.5-flash")

# 3. Helper: Speech-to-Text (STT) using free SpeechRecognition / Open-Source Whisper
def transcribe_audio(audio_bytes) -> str:
    recognizer = sr.Recognizer()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
        tmp_audio.write(audio_bytes)
        tmp_audio.close()
        path = tmp_audio.name

    try:
        with sr.AudioFile(path) as source:
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return ""
    finally:
        if os.path.exists(path):
            os.remove(path)

# 4. Helper: Text-to-Speech (TTS) using free Google TTS (gTTS)
def text_to_speech(text: str) -> str:
    tts = gTTS(text=text, lang="en", slow=False)
    tmp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_mp3.name)
    return tmp_mp3.name

# 5. Helper: Run CrewAI Agents with the chosen free LLM
def run_crewai(prompt: str, llm_model: str) -> str:
    llm = LLM(model=llm_model)

    researcher = Agent(
        role="Helpful Voice Researcher",
        goal="Provide accurate, concise, and conversational answers suitable for audio playback.",
        backstory="You are a friendly AI assistant designed to answer spoken questions clearly without heavy markdown formatting.",
        llm=llm,
        verbose=False
    )

    task = Task(
        description=f"Answer the user's request concisely in 2-4 spoken sentences: {prompt}",
        expected_output="A clear, natural-sounding spoken response.",
        agent=researcher
    )

    crew = Crew(agents=[researcher], tasks=[task], verbose=False)
    result = crew.kickoff()
    return str(result)
