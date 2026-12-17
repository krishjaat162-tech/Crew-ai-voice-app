Execute Crew on Command
​Python script with st.audio_input, Whisper STT, CrewAI agents, and TTS
​import os
import io
import streamlit as st
from openai import OpenAI
from crewai import Agent, Task, Crew, Process
​st.set_page_config(page_title="CrewAI Voice Assistant", page_icon="🎙️", layout="wide")
st.title("🎙️ CrewAI Voice-Enabled Multi-Agent App")
st.markdown("Speak a command to orchestrate your CrewAI agents, and listen to their final response.")
​with st.sidebar:
st.header("Configuration")
openai_api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
enable_tts = st.checkbox("Read Final Response Aloud (TTS)", value=True)
voice_choice = st.selectbox("TTS Voice", ["alloy", "echo", "fable", "onyx", "nova", "shimmer"], index=4)
st.markdown("---")
st.markdown("Required Packages:\npip install streamlit crewai openai")
​if not openai_api_key:
st.warning("Please enter your OpenAI API key in the sidebar (or set OPENAI_API_KEY) to begin.")
st.stop()
​os.environ["OPENAI_API_KEY"] = openai_api_key
client = OpenAI(api_key=openai_api_key)
​def transcribe_audio(audio_bytes) -> str:
audio_file = io.BytesIO(audio_bytes)
audio_file.name = "voice_command.wav"
transcript = client.audio.transcriptions.create(
model="whisper-1",
file=audio_file
)
return transcript.text
​def text_to_speech(text: str, voice: str) -> bytes:
response = client.audio.speech.create(
model="tts-1",
voice=voice,
input=text[:4096]
)
return response.content
​def run_crew(user_prompt: str) -> str:
researcher = Agent(
role="Senior Research Analyst",
goal="Gather accurate, relevant insights and structure key facts for the user's voice request.",
backstory="You are an analytical researcher skilled at quickly breaking down spoken user requests into clear, actionable findings.",
verbose=True,
allow_delegation=False
)
​st.subheader("1. Give Your Voice Command")
audio_value = st.audio_input("Record a voice command")
text_fallback = st.text_input("Or type a command manually:", placeholder="e.g., Plan a 3-day tech conference agenda in Tokyo")
​command_text = None
​if audio_value is not None:
with st.spinner("Transcribing your voice command..."):
try:
command_text = transcribe_audio(audio_value.getvalue())
st.success(f"Transcribed Command: {command_text}")
except Exception as e:
st.error(f"Transcription error: {e}")
elif text_fallback.strip():
command_text = text_fallback.strip()
​if command_text and st.button("Run CrewAI Agents", type="primary"):
st.subheader("2. Agent Execution & Output")
with st.spinner("Agents are collaborating on your request..."):
try:
final_output = run_crew(command_text)
st.markdown("### Final Response")
st.write(final_output)
