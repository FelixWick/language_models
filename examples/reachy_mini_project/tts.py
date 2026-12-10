import time
import pyttsx3
from reachy_mini import ReachyMini
# Import the helper utility for head positioning
from reachy_mini.utils import create_head_pose 

def main():
    # 1. Initialize the Text-to-Speech engine on your computer
    tts_engine = pyttsx3.init()
    
    print("Connecting to Reachy Mini MuJoCo Simulation...")
    # 2. Use a context manager to handle the connection lifecycle safely
    with ReachyMini() as mini:
        print("Connected successfully! Waking up the robot...")
        mini.wake_up()
        time.sleep(1.0)
        
        # 3. Look forward using a proper 4x4 matrix pose
        print("Moving head to face forward...")
        
        # create_head_pose() with no arguments defaults to the neutral forward position
        forward_pose = create_head_pose() 
        
        mini.goto_target(
            head=forward_pose, 
            duration=1.0
        )
        time.sleep(1.0)
        
        # 4. Trigger the speech
        text_to_say = "Hello Thea, Frieda, and Lina! I am Reachy Mini Lite, powered by my host computer."
        print(f"Speaking: '{text_to_say}'")
        
        tts_engine.say(text_to_say)
        tts_engine.runAndWait()  # Blocks the script until speaking finishes
        
        print("Finished speaking. Putting Reachy back to sleep...")

if __name__ == "__main__":
    main()

