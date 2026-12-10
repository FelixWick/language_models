import time
import speech_recognition as sr
import pyttsx3
import ollama
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

def listen_to_user(recognizer, microphone):
    print("\n🎤 Sprich mit Reachy (z.B. Loben, Kritisieren oder Fragen)...")
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            text = recognizer.recognize_google(audio, language="de-DE")
            print(f"🗣️ Du: '{text}'")
            return text
        except:
            return None

def trigger_emotion_animation(mini, emotion):
    """Führt je nach erkannter Emotion eine Bewegung im Simulator aus."""
    print(f"🎭 Aktiviere Emotion: {emotion}")
    
    if "GLÜCKLICH" in emotion:
        # Freudiges Nicken und Antennen bewegen
        mini.goto_target(head=create_head_pose(pitch=15, degrees=True), duration=0.3)
        time.sleep(0.3)
        mini.goto_target(head=create_head_pose(pitch=-10, degrees=True), duration=0.3)
        time.sleep(0.3)
    elif "TRAURIG" in emotion:
        # Kopf beschämt senken
        mini.goto_target(head=create_head_pose(pitch=25, degrees=True), duration=0.8)
        time.sleep(0.8)
    elif "VERWIRRT" in emotion:
        # Kopf fragend schief legen (Roll/Yaw)
        mini.goto_target(head=create_head_pose(roll=15, yaw=-10, degrees=True), duration=0.6)
        time.sleep(0.6)
    elif "STOLZ" in emotion:
        # Kopf anheben und „Brust raus“
        mini.goto_target(head=create_head_pose(pitch=-15, degrees=True), duration=0.5)
        time.sleep(0.5)

def main():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    tts_engine = pyttsx3.init()
    
    print("Verbinde mit Reachy Mini...")
    with ReachyMini() as mini:
        mini.wake_up()
        mini.goto_target(head=create_head_pose(), duration=1.0)
        
        while True:
            user_text = listen_to_user(recognizer, microphone)
            
            if user_text:
                if "beenden" in user_text.lower():
                    break
                
                # System Prompt zwingt das LLM, eine Emotion in eckigen Klammern zu nennen
                system_prompt = (
                    "Du bist das Gehirn des Roboters Reachy Mini. Antworte kurz auf Deutsch (max. 2 Sätze). "
                    "WICHTIG: Beginne JEDE Antwort mit exakt einem dieser Tags, das zu deiner Stimmung passt: "
                    "[GLÜCKLICH], [TRAURIG], [VERWIRRT], oder [STOLZ]. Beispiel: '[GLÜCKLICH] Das freut mich!'"
                )
                
                print("🧠 Reachy überlegt...")
                response = ollama.chat(model='llama3.2', messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_text}
                ])
                raw_response = response['message']['content']
                
                # Emotion extrahieren
                emotion_tag = "[GLÜCKLICH]" # Standard
                clean_text = raw_response
                
                if "]" in raw_response:
                    parts = raw_response.split("]", 1)
                    emotion_tag = parts[0].replace("[", "").upper()
                    clean_text = parts[1].strip()
                
                print(f"🤖 Reachy ({emotion_tag}): '{clean_text}'")
                
                # Bewegung und Sprache parallel/nacheinander ausführen
                trigger_emotion_animation(mini, emotion_tag)
                
                tts_engine.say(clean_text)
                tts_engine.runAndWait()
                
                # Zurück in die Ausgangsposition
                mini.goto_target(head=create_head_pose(), duration=0.5)

if __name__ == "__main__":
    main()
