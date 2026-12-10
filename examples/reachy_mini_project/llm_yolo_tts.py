import time
import cv2
import torch
import speech_recognition as sr
import pyttsx3
import ollama
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from ultralytics import YOLO

# 1. Hardware-Beschleunigung für Mac (YOLO)
device = "mps" if torch.backends.mps.is_available() else "cpu"
yolo_model = YOLO("yolov8n.pt").to(device)

def listen_to_user(recognizer, microphone):
    """Nimmt Sprache über das PC-Mikrofon auf."""
    print("\n🎤 Ich höre zu... Stell mir eine Frage oder gib einen Befehl.")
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
    """Nutzt YOLOv8, um eine Liste der aktuell sichtbaren Objekte zu erstellen."""
    frame = mini.media.get_frame()
    if frame is None:
        return []
    
    results = yolo_model(frame.copy(), verbose=False)
    detected_objects = []
    
    # Extrahiere die Namen der erkannten Klassen (z.B. 'cup', 'sports ball')
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = yolo_model.names[class_id]
            detected_objects.append(label)
            
    return list(set(detected_objects)) # Duplikate entfernen

def ask_robot_brain(user_query, visible_objects):
    """Fragt das lokale Ollama-Modell und bittet um präzise Roboter-Antworten."""
    
    # System-Prompt definiert die Persönlichkeit und Fähigkeiten des Roboters
    system_prompt = (
        "Du bist das Gehirn des Roboters Reachy Mini. Antworte kurz, freundlich und in maximal 2 Sätzen auf Deutsch. "
        f"Du hast Augen. Aktuell siehst du folgende Objekte vor dir auf dem Tisch: {', '.join(visible_objects) if visible_objects else 'Keine Objekte erkannt'}. "
        "WICHTIG: Wenn der Nutzer dich bittet, wegzuschauen oder sich umzusehen, antworte mit dem exakten Wort '[BEWEGUNG]' am Anfang deiner Antwort, gefolgt von deinem Text."
    )
    
    try:
        response = ollama.chat(model='llama3.2', messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_query}
        ])
        return response['message']['content']
    except Exception as e:
        return f"Fehler mit Ollama: {str(e)}"

def main():
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    tts_engine = pyttsx3.init()
    
    print("Verbinde mit Reachy Mini und starte Gehirn...")
    with ReachyMini() as mini:
        mini.wake_up()
        mini.goto_target(head=create_head_pose(), duration=1.0)
        time.sleep(1.0)
        
        while True:
            # Step 1: Hören
            user_text = listen_to_user(recognizer, microphone)
            
            if user_text:
                if "beenden" in user_text.lower() or "tschüss" in user_text.lower():
                    print("🤖 Tschüss!")
                    break
                
                # Step 2: Sehen (YOLO scannt die Umgebung)
                objects = get_visible_objects(mini)
                print(f"👁️ Reachy sieht aktuell: {objects}")
                
                # Step 3: Denken (Ollama verarbeitet Text + visuelle Daten)
                print("🧠 Reachy denkt nach...")
                robot_response = ask_robot_brain(user_text, objects)
                print(f"🤖 Reachy: '{robot_response}'")
                
                # Step 4: Handeln (Prüfen, ob das LLM eine Bewegung triggern möchte)
                if "[BEWEGUNG]" in robot_response:
                    robot_response = robot_response.replace("[BEWEGUNG]", "").strip()
                    print("🔄 Bewegung erkannt! Reachy schaut sich um...")
                    # Kopf nach links drehen
                    mini.goto_target(head=create_head_pose(yaw=30, degrees=True), duration=1.0)
                    time.sleep(1.0)
                
                # Step 5: Sprechen
                tts_engine.say(robot_response)
                tts_engine.runAndWait()
                
                # Kopf wieder zentrieren, falls er bewegt wurde
                mini.goto_target(head=create_head_pose(), duration=1.0)

if __name__ == "__main__":
    main()

