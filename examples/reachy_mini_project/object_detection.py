import time
import cv2
import torch
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from ultralytics import YOLO

def main():
    # 1. Device wählen: Wenn M1/M2/M3/M4 Mac, nutze MPS für Hardware-Beschleunigung
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Lade YOLOv8 Modell auf Gerät: {device.upper()}...")
    
    # Lädt das kleine, extrem schnelle YOLOv8-nano Modell (wird beim ersten Mal auto-downloaded)
    model = YOLO("yolov8n.pt").to(device)
    
    print("Verbinde mit Reachy Mini MuJoCo Simulation...")
    with ReachyMini() as mini:
        mini.wake_up()
        time.sleep(1.0)
        
        # Kopf nach vorne ausrichten
        mini.goto_target(head=create_head_pose(), duration=1.0)
        time.sleep(1.0)
        
        print("\n🚀 YOLOv8 Objekterkennung gestartet. Drücke 'q' zum Beenden.")
        
        try:
            while True:
                # Frame von der Simulation holen
                frame = mini.media.get_frame()
                
                if frame is not None:
                    # KORREKTUR: Beschreibbare Kopie für OpenCV/YOLO erstellen
                    img_copy = frame.copy()
                    
                    # 2. YOLO-Erkennung auf dem aktuellen Frame ausführen
                    # verbose=False verhindert, dass das Terminal mit Logs überflutet wird
                    results = model(img_copy, verbose=False)
                    
                    # 3. Die erkannten Objekte direkt auf das Bild zeichnen (.plot() generiert das Overlay)
                    annotated_frame = results[0].plot()
                    
                    # Ergebnis anzeigen
                    cv2.imshow("Reachy Mini - YOLOv8 Erkennung", annotated_frame)
                
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                    
        finally:
            cv2.destroyAllWindows()
            print("Beendet. Setze Reachy schlafen...")

if __name__ == "__main__":
    main()

