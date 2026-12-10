import time
import cv2
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

def main():
    print("Verbinde mit der Reachy Mini MuJoCo Simulation...")
    
    with ReachyMini() as mini:
        print("Verbunden! Wecke den Roboter auf...")
        mini.wake_up()
        time.sleep(1.0)
        
        # Kopf nach vorne ausrichten
        mini.goto_target(head=create_head_pose(), duration=1.0)
        time.sleep(1.0)
        
        print("\n🎥 Kamerastream gestartet.")
        print("Drücke 'q' im Videofenster, um das Programm zu beenden.")
        
        try:
            while True:
                # KORREKTUR: Zugriff über das .media Objekt
                frame = mini.media.get_frame()
                
                if frame is not None:
                    # Bild im OpenCV-Fenster anzeigen
                    cv2.imshow("Reachy Mini - Roboter Ansicht", frame)
                else:
                    print("Warnung: Konnte kein Kamerabild empfangen.")
                
                # 10ms auf 'q' Taste warten zum Abbrechen
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    print("Exiting...")
                    break
                    
        except KeyboardInterrupt:
            print("\nProgramm durch Nutzer abgebrochen.")
            
        finally:
            cv2.destroyAllWindows()
            print("Kamerastream beendet. Setze Reachy schlafen...")

if __name__ == "__main__":
    main()

