"""Check that chat can be read.  Usage:  py check_chat.py <youtube-or-twitch-live-link>
Prints every chat message it receives for 30 seconds, and says which reader worked."""
import sys
import time
from app import chat as chat_mod, links

url = sys.argv[1] if len(sys.argv) > 1 else input("Live link: ").strip()
p = links.parse_url(url)
ident = p["ident"]
if p["platform"] == "youtube":
    info = links.inspect(p["url"])
    ident = info.get("id") or ident
    print("YouTube video id:", ident)
got = []
def on(text):
    got.append(text)
    print(f"  [{getattr(c, 'last_user', '?')}] {text}")
c = chat_mod.TwitchChat(ident, on) if p["platform"] == "twitch" else chat_mod.YouTubeChat(ident, on)
c.start()
t0 = time.time()
while time.time() - t0 < 30:
    time.sleep(1)
print(f"\nconnected={c.connected} reader={getattr(c, 'backend', 'twitch')} messages={len(got)}")
print("error:", c.error)
c.stop()
