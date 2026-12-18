import os
import tempfile
import streamlit as st
from gtts import gTTS
import speech_recognition as sr
from langchain_google_genai import ChatGoogleGenerativeAl

# 1. Configure Streamlit Page
st.set_page_config(page_title="Free Voice AI Assistant (CrewAI + Google TTS)", page_icon="🎙️")
st.title("🎙️ Voice-Enabled CrewAI Assistant")
st.markdown("Powered by **CrewAI**, **Ollama (Local Open-Source LLM)**, **SpeechRecognition**, and **Google TTS (gTTS)** — zero OpenAI API costs!")

# 2. Sidebar for Model Selection (Free Local Ollama or Free Tier Gemini)
with st.sidebar:
    st.header("⚙️ Free LLM Settings")
    provider = st.selectbox("Choose Free LLM Provider", ["Ollama (100% Local &amp; Free)", "Google Gemini (Free Tier API)"])
    if provider == "Ollama (100% Local &amp; Free)":
        model_name = st.text_input("Ollama Model", value="ollama/llama3.2")
        st.info("Ensure Ollama is running locally (e.g., `ollama run llama3.2`).")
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
        tmp_path = tmp_audio.name

    try:
        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)
            # Uses free Google Web Speech API; can swap to recognizer.recognize_whisper(audio_data) for offline Whisper
            return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError:
        return ""
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return ""
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# 4. Helper: Text-to-Speech (TTS) using free Google TTS (gTTS)
def text_to_speech(text: str) -> str:
    tts = gTTS(text=text, lang="en", slow=False)
    tmp_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_mp3.name)
    return tmp_mp3.name

# 5. Helper: Run CrewAI Agents with the chosen free LLM
def run_crewai(prompt: str, llm_model: str) -> str:
    Ilm = ChatGoogleGenerativeAI(model=IIm_model)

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

# 6. Main Streamlit Voice &amp; Text UI
audio_input = st.audio_input("Record your question")
text_input = st.chat_input("Or type your question here...")

user_query = None

if audio_input is not None:
    with st.spinner("Transcribing your voice..."):
        user_query = transcribe_audio(audio_input.getvalue())
        if not user_query:
            st.warning("Could not understand the audio. Please try speaking again.")
elif text_input:
    user_query = text_input

if user_query:
    with st.chat_message("user"):
        st.write(user_query)

    with st.spinner("CrewAI is thinking..."):
        try:
            response_text = run_crewai(user_query, model_name)
        except Exception as e:
            st.error(f"CrewAI execution failed: {e}")
            response_text = None

    if response_text:
        with st.chat_message("assistant"):
            st.write(response_text)
            with st.spinner("Generating Google TTS audio..."):
                audio_file_path = text_to_speech(response_text)
                st.audio(audio_file_path, format="audio/mp3", autoplay=True)
                if os.path.exists(audio_file_path):
                    os.remove(audio_file_path)

