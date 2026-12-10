import time
import cv2
import torch
import asyncio
import speech_recognition as sr
import pyttsx3
import ollama
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from ultralytics import YOLO

# 1. Hardware-Beschleunigung für Mac (YOLO)
device = "mps" if torch.backends.mps.is_available() else "cpu"
yolo_model = YOLO("yolov8n.pt").to(device)

# Globaler Zeiger auf die Reachy-Instanz für die Tools
global_mini = None

# ==========================================
# ROBOTER-WERKZEUGE (TOOLS) DEFINITION
# ==========================================

def move_robot_head(arguments: dict):
    """Führt die tatsächliche Kopfbewegung auf dem Roboter aus."""
    global global_mini
    yaw = arguments.get("yaw", 0.0)
    pitch = arguments.get("pitch", 0.0)
    
    if global_mini is not None:
        print(f"🤖 [Tool Call] Bewege Kopf zu Yaw: {yaw}°, Pitch: {pitch}°")
        pose = create_head_pose(yaw=yaw, pitch=pitch, degrees=True)
        global_mini.goto_target(head=pose, duration=1.0)
        time.sleep(1.0)
        return f"Erfolgreich bewegt zu yaw={yaw}, pitch={pitch}"
    return "Fehler: Roboter nicht verbunden."

def get_ollama_tools():
    """Definiert das Tool-Schema im von Ollama erwarteten Format."""
    return [{
        'type': 'function',
        'function': {
            'name': 'move_robot_head',
            'description': 'Dreht oder neigt den Kopf des Roboters Reachy Mini, um sich umzusehen.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'yaw': {'type': 'number', 'description': 'Horizontale Drehung in Grad. Links positiv (z.B. 30), rechts negativ (z.B. -30).'},
                    'pitch': {'type': 'number', 'description': 'Vertikale Neigung in Grad. Runter positiv (z.B. 15), hoch negativ (z.B. -15).'}
                },
                'required': ['yaw', 'pitch']
            }
        }
    }]

# ==========================================
# ROBOTER PIPELINE
# ==========================================

def listen_to_user(recognizer, microphone):
    print("\n🎤 Ich höre zu... (z.B. 'Schau mal nach links' oder 'Guck nach unten')")
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source)
    try:
        text = recognizer.recognize_google(audio, language="de-DE")
        print(f"🗣️ Du: '{text}'")
        return text
    except:
        print("❌ Konnte dich nicht verstehen.")
        return None

def get_visible_objects(mini):
    frame = mini.media.get_frame()
    if frame is None:
        return []
    results = yolo_model(frame.copy(), verbose=False)
    detected_objects = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            detected_objects.append(yolo_model.names[class_id])
    return list(set(detected_objects))

def main():
    global global_mini
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    tts_engine = pyttsx3.init()
    
    ollama_tools = get_ollama_tools()
    
    print("Verbinde mit Reachy Mini und initialisiere Gehirn...")
    with ReachyMini() as mini:
        global_mini = mini  # Für die Tool-Funktion verfügbar machen
        mini.wake_up()
        mini.goto_target(head=create_head_pose(), duration=1.0)
        time.sleep(1.0)
        
        while True:
            user_text = listen_to_user(recognizer, microphone)
            
            if user_text:
                if "beenden" in user_text.lower() or "tschüss" in user_text.lower():
                    print("🤖 Tschüss!")
                    break
                
                objects = get_visible_objects(mini)
                print(f"👁️ Reachy sieht aktuell: {objects}")
                
                system_prompt = (
                    "Du bist das Gehirn des Roboters Reachy Mini. Antworte kurz und direkt auf Deutsch. "
                    f"Aktuell siehst du folgende Objekte vor dir: {', '.join(objects) if objects else 'Keine'}. "
                    "Nutze das Werkzeug 'move_robot_head', wenn der Nutzer dich explizit bittet, dich umzusehen, wegzuschauen oder in eine Richtung zu blicken."
                )
                
                print("🧠 Reachy denkt nach...")
                # Übergabe des Prompts UND der Tools an Ollama
                response = ollama.chat(
                    model='llama3.2',
                    messages=[
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_text}
                    ],
                    tools=ollama_tools
                )
                
                # Prüfen, ob Ollama ein Werkzeug aufrufen möchte
                if response['message'].get('tool_calls'):
                    for tool_call in response['message']['tool_calls']:
                        tool_name = tool_call['function']['name']
                        tool_args = tool_call['function']['arguments']
                        
                        if tool_name == "move_robot_head":
                            move_robot_head(tool_args)
                    
                    final_reply = "Ich habe mich wie gewünscht umgesehen."
                else:
                    final_reply = response['message']['content']
                
                print(f"🤖 Reachy: '{final_reply}'")
                tts_engine.say(final_reply)
                tts_engine.runAndWait()
                
                # Kopf nach dem Sprechen wieder zentrieren
                mini.goto_target(head=create_head_pose(), duration=1.0)

if __name__ == "__main__":
    main()
