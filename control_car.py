import urllib.request
from pynput import keyboard
import threading
import time
BASE = "http://192.168.4.1"

distance1 = None
distance2 = None
distance3 = None

distance_lock = threading.Lock()

def _get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=2) as r:
            return r.read().decode()
    except Exception as e:
        print("Error:", e)
        return None


def distance_loop(printing=False):
    global distance1, distance2, distance3
    if printing:
        print(
                f"d3: links | "
                f"d2: vooruit | "
                f"d1: rechts"
            )
    while driving:
        d1, d2, d3 = distance()
        if printing:
            print(
                f"d3: {d3} | "
                f"d2: {d2} | "
                f"d1: {d1}"
            )
        with distance_lock:
            distance1 = d1
            distance2 = d2
            distance3 = d3

        time.sleep(0.05)  # 50 ms between requests

def forwards():   _get("/F")
def backwards(): _get("/B")
def left():     _get("/L")
def right():    _get("/R")
def stop():      _get("/S")
def speed(v): _get(f"/SPD?SPD={max(0, min(255, int(v)))}")

def distance():
    t = _get("/D")
    if not t:
        return (None, None, None)
    return tuple(None if x == "--" else float(x) for x in t.strip().split(","))




def on_press(key):
    global driving
    if key == keyboard.Key.left and nameIsMain:
        left()
    if key == keyboard.Key.right and nameIsMain:
        right()
    if key == keyboard.Key.up and nameIsMain:
        forwards()
    if key == keyboard.Key.down and nameIsMain:
        backwards()
    if 'char' in dir(key):     #check if char method exists,
        if key.char == 'q':    #check if it is 'q' key
            stop()
            driving=False
            stop()
            listener.stop()
            stop()
            

def on_release(key):
    if key in (
        keyboard.Key.up,
        keyboard.Key.down,
        keyboard.Key.left,
        keyboard.Key.right
    ):
        stop()

#non blocking
'''listener = keyboard.Listener(
    on_press=on_press,
    on_release=on_release)
listener.start()
'''

driving = True

# Start distance measurements independently
distance_thread = threading.Thread(
    target=distance_loop,
    daemon=True
)
distance_thread.start()
if __name__ == "__main__":
    nameIsMain=True
    # Collect events until released
    with keyboard.Listener(
            on_press=on_press,
            on_release=on_release) as listener:
        listener.join()
else:
    # ...or, in a non-blocking fashion:
    listener = keyboard.Listener(
        on_press=on_press,
        on_release=on_release)
    listener.start()