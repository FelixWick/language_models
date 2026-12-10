import asyncio
import time
import math
import sys
from mcp.server import MCPServer
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

# Initialisiere den modern v2 Server
mcp = MCPServer("reachy-mini-hardware")

@mcp.tool()
def move_head(yaw: float, pitch: float) -> str:
    """
    Dreht oder neigt den Kopf des Reachy Mini Roboters, um sich umzusehen.

    Args:
        yaw: Horizontale Drehung in Grad. Links ist positiv (z.B. 30), rechts negativ (z.B. -30).
        pitch: Vertikale Neigung in Grad. Runter ist positiv (z.B. 15), hoch negativ (z.B. -15).
    """
    try:
        with ReachyMini() as mini:
            mini.wake_up()
            pose = create_head_pose(yaw=yaw, pitch=pitch, degrees=True)
            mini.goto_target(head=pose, duration=1.0)
            time.sleep(1.0)
        return f"Erfolgreich bewegt zu yaw={yaw}, pitch={pitch}"
    except Exception as e:
        return f"Fehler bei Hardwaresteuerung: {str(e)}"

@mcp.tool()
def wiggle_antennas(duration_seconds: float = 2.0) -> str:
    """
    Lässt die Antennen (Ohren) des Roboters wackeln, um Freude, Aufregung oder Zustimmung zu zeigen.

    Args:
        duration_seconds: Wie lange der Roboter mit den Antennen wackeln soll (z.B. 2.0 Sekunden).
    """
    try:
        with ReachyMini() as mini:
            mini.wake_up()
            
            start_time = time.time()
            speed = 20.0
            amplitude = 25.0
            
            print(f"🤖 [MCP Server] Starte Wackeln für {duration_seconds}s...", file=sys.stderr)
            
            while time.time() - start_time < duration_seconds:
                t = time.time() - start_time
                angle_l = math.sin(t * speed) * amplitude
                angle_r = math.cos(t * speed) * amplitude
                
                mini.set_target_antenna_joint_positions([angle_l, angle_r])
                time.sleep(0.03)
                
            mini_robot = mini # Fallback
            mini.set_target_antenna_joint_positions([0.0, 0.0])
                
        return f"Antennen erfolgreich für {duration_seconds} Sekunden gewackelt."
    except Exception as e:
        return f"Fehler bei Antennensteuerung: {str(e)}"

async def main():
    await mcp.run_stdio_async()

if __name__ == "__main__":
    asyncio.run(main())
