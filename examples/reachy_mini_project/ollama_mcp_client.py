import asyncio
import speech_recognition as sr
import pyttsx3
import ollama
import sys
from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters 

running = True

def listen_to_user(recognizer, microphone):
    print("\n🎤 [MCP v2 Smart-Brain] Ich höre zu... (z.B. 'Freu dich' oder 'Blicke nach links')")
    with microphone as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            text = recognizer.recognize_google(audio, language="de-DE")
            print(f"🗣️ Du: '{text}'")
            return text
        except sr.WaitTimeoutError:
            return None
        except:
            return None

async def run_robot_brain():
    global running
    recognizer = sr.Recognizer()
    microphone = sr.Microphone()
    tts_engine = pyttsx3.init()
    
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["reachy_mcp_server.py"],
        env=None
    )
    
    print("Starte Verbindung zum MCP-Serverprozess...")
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            
            # Tools vom Server holen
            mcp_tools_response = await session.list_tools()
            ollama_tools = []
            for tool in mcp_tools_response.tools:
                ollama_tools.append({
                    'type': 'function',
                    'function': {
                        'name': tool.name,
                        'description': tool.description,
                        'parameters': tool.input_schema
                    }
                })
            
            print(f"✅ MCP-Verbindung steht. {len(ollama_tools)} Tools dynamisch geladen!")
            
            tts_engine.say("Systeme online. MCP-Gehirn gestartet.")
            tts_engine.runAndWait()

            base_prompt = (
                "Du bist das Gehirn von Reachy Mini. Antworte kurz, menschlich und direkt auf Deutsch (max. 2 Sätze).\n"
                "Nutze deine Tools im Hintergrund, um Befehle auszuführen. Befolge dabei diese emotionalen Regeln:\n"
                "1. Wenn der Nutzer dich lobt oder du Freude empfindest, NUTZE das Werkzeug 'wiggle_antennas' (duration_seconds=3.0), um dich zu freuen.\n"
                "2. Wenn der Nutzer dich kritisiert oder du traurig bist, NUTZE das Werkzeug 'move_head' mit den exakten Werten yaw=0.0 und pitch=25.0, um Scham zu zeigen.\n"
                "3. Wenn der Nutzer dir eine Richtungsanweisung gibt (z.B. wegschauen, links blicken), nutze das Werkzeug 'move_head'.\n"
                "WICHTIG: Schreibe NIEMALS JSON-Code oder Funktionsnamen in deinen Antworttext!"
            )

            messages = [
                {'role': 'system', 'content': base_prompt}
            ]
            
            while running:
                loop = asyncio.get_running_loop()
                user_text = await loop.run_in_executor(None, listen_to_user, recognizer, microphone)
                
                if user_text:
                    if "beenden" in user_text.lower() or "tschüss" in user_text.lower():
                        print("🤖 Beende MCP Client...")
                        running = False
                        break
                        
                    messages.append({'role': 'user', 'content': user_text})
                    
                    print("🧠 Reachy denkt nach...")
                    response = ollama.chat(model='llama3.2', messages=messages, tools=ollama_tools)
                    
                    if response['message'].get('tool_calls'):
                        messages.append(response['message'])
                        
                        for tool_call in response['message']['tool_calls']:
                            t_name = tool_call['function']['name']
                            t_args = tool_call['function']['arguments']
                            
                            # Typkonvertierung für das v2 SDK
                            if 'duration_seconds' in t_args:
                                t_args['duration_seconds'] = float(t_args['duration_seconds'])
                            if 'yaw' in t_args:
                                t_args['yaw'] = float(t_args['yaw'])
                            if 'pitch' in t_args:
                                t_args['pitch'] = float(t_args['pitch'])
                            
                            print(f"🔄 Sende MCP-Befehl an Server: {t_name} mit {t_args}")
                            mcp_result = await session.call_tool(t_name, arguments=t_args)
                            
                            server_text = "Keine Rückmeldung"
                            if mcp_result.content and len(mcp_result.content) > 0:
                                server_text = mcp_result.content[0].text
                                
                            print(f"📥 MCP Server Ergebnis: {server_text}")
                            
                            messages.append({
                                'role': 'tool',
                                'name': t_name,
                                'content': server_text
                            })
                        
                        print("🧠 Reachy formuliert Antwort zum Tool-Erfolg...")
                        second_response = ollama.chat(model='llama3.2', messages=messages)
                        final_reply = second_response['message']['content']
                    else:
                        final_reply = response['message']['content']
                        messages.append(response['message'])
                        
                    print(f"🤖 Reachy: '{final_reply}'")
                    tts_engine.say(final_reply)
                    tts_engine.runAndWait()

if __name__ == "__main__":
    try:
        asyncio.run(run_robot_brain())
    except KeyboardInterrupt:
        print("\nSauber beendet.")
