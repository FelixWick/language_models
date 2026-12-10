import time
import speech_recognition as sr
import pyttsx3
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

def listen_to_user(recognizer, microphone):
    """Captures audio from the host computer mic and transcribes it."""
    print("\n🎤 Listening... Speak into your computer's microphone.")
    with microphone as source:
        # Adjust for ambient background noise
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source)
        
    print("⏳ Transcribing speech...")
    try:
        # Use Google's free web speech API to convert audio to text
        text = recognizer.recognize_google(audio)
        print(f"🗣️ You said: \"{text}\"")
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand the audio.")
        return None
    except sr.RequestError as e:
        print(f"❌ API error; check internet connection: {e}")
        return None

def main():
    # Initialize speech recognition and text-to-speech tools
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    tts_engine = pyttsx3.init()
    
    print("Connecting to Reachy Mini MuJoCo Simulation...")
    with ReachyMini() as mini:
        print("Connected! Waking up the robot...")
        mini.wake_up()
        time.sleep(1.0)
        
        # Step 1: Listen to your voice
        user_text = listen_to_user(recognizer, microphone)
        
        if user_text:
            # Step 2: Animate Reachy's head before responding
            print("Moving head to face forward...")
            forward_pose = create_head_pose()
            mini.goto_target(head=forward_pose, duration=1.0)
            time.sleep(1.0)
            
            # Step 3: Make Reachy repeat what it heard
            response_text = f"You told me: {user_text}"
            print(f"🤖 Reachy says: \"{response_text}\"")
            
            tts_engine.say(response_text)
            tts_engine.runAndWait()
            
        print("\nPutting Reachy back to sleep...")

if __name__ == "__main__":
    main()
