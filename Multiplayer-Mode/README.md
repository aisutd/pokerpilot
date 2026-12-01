# Poker Pilot Online

Multiplayer version of Poker Pilot: up to ten people play No-Limit Texas
Hold'em in the same room, in real time over WebSockets. It uses the
same table UI and AI players as `PokerPilot-Website`; rules are handled by
[pokerkit](https://github.com/uoftcprg/pokerkit).

## Run it

Needs Python 3.11+ and, for the table chat, Node.js 20.19+ with npm.
The shared account database must be configured in the repository-root `.env`;
apply `backend/migrations/001_auth_uniqueness.sql` and
`backend/migrations/002_leaderboard.sql` in Supabase before creating or joining
rooms.

Double-click `start.bat`. It sets everything up the first time, builds the
chat box, starts the chat server in a minimized window and opens the site.
Or manually:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
npm ci --prefix client
npm run build --prefix client
npm ci --prefix chat-api
npm start --prefix chat-api          # chat server, port 3000 (leave it running)
```

and in a second terminal:

```powershell
.venv\Scripts\python app.py
```

Then open <http://127.0.0.1:5001>. It uses port 5001 so it can run beside
the single-player site on 5000. Set `PORT` to change it.

## Playing with others

1. The site opens on the front page. Click **PLAY** (Stats and Leaderboard
   show your results and the standings).
2. Enter your name and click **Create room**. You get a five-letter code.
3. Friends on the same Wi-Fi open the invite link shown in the room
   (`http://<your PC's IP>:5001/?room=CODE`, which skips the front page) or
   type the code. If their browser can't connect, allow Python through
   Windows Firewall for private networks.
4. The host sets up the table. The seats sit around a small table; the host
   can click **+ Add AI** on an open seat to seat an AI player there, and
   **×** to take one out again (before the game starts).
   - **Players only (PvP)**: at least two players, people or AI players the
     host added. If the host has filled every seat, a friend who joins before
     the game takes an AI player's seat.
   - **Fill seats with AI (PvE)**: AI players (Easy / Medium / Hard) take
     every empty seat when the game starts, so you can also play alone or
     with one friend.
   - In both modes the host sets the table size (2 to 10 seats) with
     **Seats − / +**. The same control is in the table's top bar during the
     game. Seats can be added at any time and go to whoever is waiting (in
     PvE, otherwise to an AI player at the next hand). An empty seat can be
     removed between hands. There are ten AI players, so a ten-seat PvE table
     fills up.
5. The host clicks **Start game**.

**Testing alone:** open the invite link in a second browser tab. Each tab
is a separate player. A reload keeps your seat.

### Table rules

- Everyone starts with $200; blinds are $1/$2.
- You have 30 seconds per decision. When time runs out you check if that
  is free, otherwise you fold. Players who disconnect or leave get 4 seconds.
- The next hand starts 6 seconds after the last one ends.
- People who join mid-game sit down at the next hand. If no seat is open
  they take an AI player's seat (preferring one that is out of chips); if
  the table is full of people they wait for a seat.
- Out of chips? Click **Rebuy $200**. If only one player has chips left,
  the game pauses until someone rebuys, someone joins, or the host resets
  everyone's chips.
- If the host leaves, the next player becomes host.

### Rigged first hand

`RIG_FIRST_SHOWDOWN` in `engine/room.py` is on. In each room, the first hand
that reaches the river with the host still in is stacked so the host's two
cards win it:

- The server orders the undealt cards at the start of the hand so the host has
  the best hand outright by the river. If that hand doesn't reach the river
  (for example, the host folds), the next hand is set up the same way.
- One AI player never folds in that hand, so it ends in a showdown. AI players
  raise at most once per street, at most half the pot, and stop raising once
  the pot reaches $30 (`RIG_POT_LIMIT`).
- The AI Advisor always says check/call in that hand, and if the host's turn
  clock runs out it calls instead of folding.

Set `RIG_FIRST_SHOWDOWN = False` to deal every hand fairly.

### Leaderboard

Open **Leaderboard** from the lobby or the in-game Menu. It ranks registered
players by their cumulative net winnings from completed multiplayer hands.
Only engine-settled results are saved; retries are idempotent.

### Table chat

Players in a room can talk in the **Chat with fellow Pokermates** window in
the lower-right corner, headed with the room code (Poker game: CODE). Drag it by its header; **−** / **+** folds it away.
It starts folded in the waiting room and on small screens. The chat joins
automatically using your table name, so unread messages are counted even while
the window is closed.

Other players see a notice when you join chat. The Chat button shows an
unread-message count while the chat is closed or minimized; opening the chat
clears the count. If browser notifications were previously allowed, messages
and joins can also trigger a desktop notification when the page is hidden.

The chat box is the team's (`client/` and `chat-api/`, from the
`websockets` / `PokerEngine-frontend` branches of `aisutd/pokerpilot`),
unchanged. Each room gets a private chat id, sent only to that room's
members, so other rooms can't read or post in it. The chat server only
relays messages and keeps no history, so a reloaded page starts with an
empty chat. The page reaches the chat server through `/chat-ws` on the game
server, so friends only need port 5001 (or the ngrok link below).

### Playing over the internet (ngrok)

While `app.py` runs it keeps an ngrok tunnel to port 5001 open: it starts
ngrok if needed, and restarts it or reopens the tunnel if it goes away
(install ngrok and run `ngrok config add-authtoken <token>` once). The
server prints the public link, and room invite links use it. Opening the
site on this PC (`127.0.0.1`, `localhost`) or by its Wi-Fi address
redirects to the public link while the tunnel is up. ngrok keeps
running after the server stops, so restarting the server keeps the same
link; the link changes only when ngrok itself restarts. Visitors see
ngrok's one-time warning page first; they click **Visit Site**.

### Look

Everything is pixel art. The front page (`static/hero.css`, `hero.js`) has
"LEARN & PLAY" in Press Start 2P over a dithered red velvet, a roulette
wheel on a felt table drawn pixel by pixel on a low-resolution canvas, and
arcade buttons. The lobby, room panel and loading screen use the same look
(`static/pixel-theme.css` and `pixel-theme.js`, loaded after the other
stylesheets): the room panel puts the seats around a small pixel table with
the room code and settings in a sidebar. Cards are a classic deck redrawn as
pixel art (`static/cards-pixel/`, from Byron Knoll's public-domain Vector
Playing Cards; see `SOURCE.txt` there), and `static/art/pixel-cards/` holds
the aces on the front page and loading screen.

### Art

The pixel art comes from the team repo (`aisutd/pokerpilot`, `main`):
player portraits from `Assets/Profiles/PlayerImages/P1`-`P10`, and chips
and the button icons from `chip_table_images`. The table (`static/art/table.jpg`,
a red felt table with a neon gold rim, and `felt.jpg`, the plain felt
inside it for phones) is newer art in the same 1024 x 559 layout. The table screen
is laid out like the mock-up in that folder: on wide screens the whole
screen is the table art, with crowned name plates, cards standing above
them, your plate bottom left with your cards in a lit box in the middle,
CHECK / FOLD / CALL / BET-RAISE along the bottom, and MENU, SETTINGS,
SOUND and the chat button bottom right. BET / RAISE opens the bet sizes;
press it again to bet. Phones held upright get the same pieces stacked.

Everyone at a table gets their own portrait. Each AI player has a fixed
one, and people get one that nobody else in the room has. Bets and the pot
show chips coloured by amount (white $1, red $5, blue $10, green $25, black
$100, purple $500, yellow $1,000). Settings (sound, naming your hand, bet
size shortcuts, player stats) are remembered in the browser.

The originals have a checkerboard painted in where they should be
transparent, so `tools/make_art.py` cuts the portraits out and slices the
chip sheet into `static/art`. To rebuild it, copy those two folders from
the team repo into one folder, then run (needs Pillow), passing the current
`static/art/table.jpg` as the table image so the newer table is kept:

```bash
python tools/make_art.py <folder with Assets/ and chip_table_images/> static/art <copy of static/art/table.jpg>
```

(Run without it, the script writes the older table from `chip_table_images`;
its `felt.jpg` crop is also slightly different from the current one.)

## Project layout

```
app.py            Flask server: room HTTP API, the /ws WebSocket, /chat/ and /chat-ws
engine/room.py    Rooms: seating, turn clocks, AI turns, per-player views
engine/bots.py    AI players (copied from PokerPilot-Website)
static/           Front page, lobby, waiting room and table (no build step)
static/art/       Portraits, chips, table, felt and icons (tools/make_art.py)
static/cards-pixel/  Card faces and back as pixel art
client/           Chat box UI (React + Vite; built into client/dist)
chat-api/         Chat server: Node.js WebSocket relay on port 3000
tests/            Room tests:  python -W error::UserWarning -m unittest tests.test_room
                  Chat relay:  npm test --prefix chat-api
tools/make_art.py Builds static/art from the team's art (see Art above)
```

### Protocol

`POST /api/rooms {"name"}` creates a room and `POST /api/rooms/join
{"name", "code"}` joins one. Both return `{"code", "token"}`. The page then
opens `ws://host/ws?code=...&token=...` and sends JSON commands:

| Message | Who |
|---------|-----|
| `{"type": "settings", "mode": "pvp\|pve", "difficulty": "easy\|medium\|hard"}` | host, before start |
| `{"type": "seats", "count": 4}` | host (2-10) |
| `{"type": "add_ai", "seat": 2}` / `{"type": "remove_ai", "seat": 2}` | host, before start |
| `{"type": "start"}` | host |
| `{"type": "action", "action": "fold\|check_call\|raise", "amount": 4500}` | player to act (amount in cents) |
| `{"type": "rebuy"}` | a player out of chips |
| `{"type": "restart"}` | host, while paused |
| `{"type": "leave"}` | anyone |

After every change, the server sends each connection
`{"type": "state", "room", "you", "game"}`. The view is personal: you see
only your own hole cards (plus cards shown at showdown), and the seats are
rotated so you sit at the bottom. Errors arrive as `{"type": "error"}`.

Rooms live in server memory. Restarting the server closes them all. Rooms
close when everyone leaves, or after 30 minutes with nobody connected.
