"""Poker Pilot Online: 6-max No-Limit Hold'em rooms over WebSockets. Friends
join a room by its code; in PvE rooms AI players fill the empty seats.

Run with:  python app.py   then open http://127.0.0.1:5001
(other devices on the same Wi-Fi: http://<this PC's IP>:5001)
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import simple_websocket
from dotenv import load_dotenv
from flask import Flask, g, jsonify, redirect, request, send_from_directory, url_for
from flask_sock import ConnectionClosed, Sock

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
load_dotenv(ROOT_DIR / '.env')
load_dotenv(ROOT_DIR / 'backend' / '.env')
from backend.auth_routes import (  # noqa: E402
    SESSION_COOKIE, add_logout_hook, get_user, register_auth, require_auth, require_csrf,
)

from engine.room import GameError, Room
from leaderboard_store import LeaderboardStore
from backend.gameplay_store import GameplayRecorder

STATIC_DIR = Path(__file__).parent / 'static'
CARD_ASSET_DIR = ROOT_DIR / 'Assets' / 'Cards'
CHAT_BUILD_DIR = Path(__file__).parent / 'client' / 'dist'  # npm run build --prefix client
PORT = int(os.environ.get('PORT', 5001))
CHAT_API_URL = os.environ.get('CHAT_API_URL', 'ws://127.0.0.1:3000/')
NGROK_API = 'http://127.0.0.1:4040/api/tunnels'  # the ngrok agent's local API
TUNNEL_CHECK_SECONDS = 5
MAX_ROOMS = 200
IDLE_SECONDS = 30 * 60  # rooms with nobody connected are closed after this
CODE_LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ'  # no I or O, they look like 1 and 0
CODE_LENGTH = 5

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path='/static')
app.secret_key = os.environ.get('POKERPILOT_SECRET') or secrets.token_hex(32)
app.config['SESSION_COOKIE_NAME'] = 'pokerpilot_multiplayer_session'
sock = Sock(app)
register_auth(app)
leaderboard_store = LeaderboardStore()

rooms: dict[str, Room] = {}
rooms_lock = threading.Lock()
WEBSITE_DIR = ROOT_DIR / 'PokerPilot-Website'
ADVISOR_CHECKPOINT = WEBSITE_DIR / 'dqn_model_surya' / 'checkpoints' / 'pokerpilot_dqn.pt'
sys.path.insert(0, str(WEBSITE_DIR))


def rigged_advice(room: Room, seat: int) -> dict:
    view = room.bot_view(seat)
    to_call_bb = view.to_call / view.big_blind
    stack_bb = view.my_stack / view.big_blind
    if view.to_call:
        label = 'Check / Call'
        reason = (
            f'Call the {to_call_bb:.1f} BB and stay in this pot. Your hand has a strong chance '
            'to come out on top by the river, so do not let it go.'
        )
    else:
        label = 'Check / Call'
        reason = 'Check and see the next card for free. Your hand has a strong chance to come out on top by the river.'

    return {
        'action': 'check_call',
        'amount': None,
        'label': label,
        'q_value_bb': None,
        'explanation': reason + f" This is the advisor's strongest play with {stack_bb:.1f} BB remaining.",
    }


def multiplayer_advice(room: Room, seat: int) -> dict:
    if room.actor_seat != seat:
        raise GameError('The AI advisor is available only on your turn.')
    if room.is_rigged_for(seat):
        return rigged_advice(room, seat)
    if not ADVISOR_CHECKPOINT.is_file():
        raise GameError('No trained DQN checkpoint is installed. Train the agent first.')

    try:
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        from dqn_model_surya.env import (
            ACTION_NAMES,
            action_to_engine_action,
            legal_action_mask,
            observation_from_table,
        )
        from dqn_model_surya.model import choose_greedy_action, load_policy
    except ImportError as error:
        raise GameError('The DQN advisor dependencies are not installed.') from error

    network, metadata = load_policy(
        str(ADVISOR_CHECKPOINT),
        ADVISOR_CHECKPOINT.stat().st_mtime_ns,
    )
    state_vector = observation_from_table(room, seat)
    if (
        metadata.get('state_size') != len(state_vector)
        or metadata.get('action_count') != len(ACTION_NAMES)
        or metadata.get('action_names') != list(ACTION_NAMES)
    ):
        raise GameError('The trained DQN checkpoint uses incompatible state/actions.')

    mask = legal_action_mask(room, seat)
    chosen, q_values = choose_greedy_action(network, state_vector, mask)
    action, amount = action_to_engine_action(room, chosen, seat)
    label = (
        'Fold'
        if action == 'fold'
        else 'Check / Call'
        if action == 'check_call'
        else f'Raise to ${amount / 100:,.2f}'
    )

    bot_view = room.bot_view(seat)
    street_name = ('Preflop', 'Flop', 'Turn', 'River')[bot_view.street]
    pot_bb = bot_view.pot / bot_view.big_blind
    to_call_bb = bot_view.to_call / bot_view.big_blind
    stack_bb = bot_view.my_stack / bot_view.big_blind
    if action == 'fold':
        if bot_view.to_call:
            reason = (
                f'Fold here to avoid investing another {to_call_bb:.1f} BB. '
                'The advisor sees the pot opportunity as less valuable than the chips you would need to continue.'
            )
        else:
            reason = 'Fold instead of putting chips into this pot. The advisor does not see enough value in continuing.'
    elif action == 'check_call':
        if bot_view.to_call:
            reason = (
                f'Calling is safer than raising. It costs {to_call_bb:.1f} BB to stay in the pot, '
                f'so you keep the opportunity to improve while risking a controlled amount.'
            )
        else:
            reason = 'Checking keeps your chips invested at zero cost and lets you see another card before deciding.'
    else:
        if bot_view.street == 0:
            reason = (
                f'Take the initiative with this raise on preflop. It grows the pot only when opponents continue '
                'and makes them pay to challenge your hand.'
            )
        else:
            reason = (
                f'Take control of the {street_name.lower()} by raising. '
                'This puts pressure on opponents and gives you a chance to win the pot before a showdown.'
            )

    return {
        'action': action,
        'amount': amount,
        'label': label,
        'q_value_bb': q_values[chosen],
        'explanation': (
            reason + f' This is the advisor\'s strongest play with {stack_bb:.1f} BB remaining.'
        ),
    }


def prune() -> None:
    """Close empty rooms and rooms nobody has been connected to for a while."""

    now = time.time()

    for code, room in list(rooms.items()):
        with room.lock:
            if room.pending_round_results or (room.gameplay is not None and room.gameplay.pending):
                continue

            idle = room.idle_since is not None and now - room.idle_since > IDLE_SECONDS

            if room.empty or idle:
                room.close()
                del rooms[code]


def find_room(code: object) -> Room:
    room = rooms.get(code.strip().upper()) if isinstance(code, str) else None

    if room is None:
        raise GameError('No room with that code. Check it and try again.')

    return room


class LeaderboardUnavailable(Exception):
    pass


def register_leaderboard_player(user: dict) -> None:
    try:
        leaderboard_store.ensure_player(user['id'], user['username'])
    except Exception as error:
        app.logger.exception('Leaderboard profile registration failed.')
        raise LeaderboardUnavailable(
            'Leaderboard storage is unavailable. Apply backend/migrations/002_leaderboard.sql and check DATABASE_URL.'
        ) from error


def persist_room_results(room: Room, *, required: bool = False) -> bool:
    with room.lock:
        gameplay_ok = room.gameplay is None or room.gameplay.flush()
        pending = list(room.pending_round_results)
        if not pending:
            return gameplay_ok

        by_player: dict[str, dict[int, int]] = {}
        for result in pending:
            player_id = str(result['account_id'])
            round_number = int(result['round_number'])
            rounds = by_player.setdefault(player_id, {})
            rounds[round_number] = rounds.get(round_number, 0) + int(result['net_cents'])

        try:
            for player_id, rounds in by_player.items():
                results = [
                    {'round_number': round_number, 'net_cents': net_cents}
                    for round_number, net_cents in rounds.items()
                ]
                leaderboard_store.save_rounds(player_id, room.leaderboard_game_id, results)
        except Exception as error:
            app.logger.exception('Leaderboard round results could not be saved.')
            if required:
                raise LeaderboardUnavailable(
                    'Leaderboard storage is unavailable. Check the database and retry.'
                ) from error
            return False

        del room.pending_round_results[:len(pending)]
        return gameplay_ok


def persist_all_room_results(*, required: bool = False) -> bool:
    with rooms_lock:
        current_rooms = list(rooms.values())

    return all([persist_room_results(room, required=required) for room in current_rooms])


def player_belongs_to_user(player, user) -> bool:
    return player is not None and str(player.account_id) == str(user['id'])


def lan_address() -> str | None:
    """This computer's address on the local network, for sharing links."""

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(('10.255.255.255', 1))  # no packet is sent
            return probe.getsockname()[0]
    except OSError:
        return None


def ngrok_tunnels() -> list[dict] | None:
    """The running ngrok agent's tunnels, or None if no agent is running."""

    try:
        with urlopen(NGROK_API, timeout=2) as response:
            return json.load(response)['tunnels']
    except (OSError, ValueError, KeyError):
        return None


def public_url() -> str | None:
    """This server's public ngrok link, if a tunnel to it is open."""

    for tunnel in ngrok_tunnels() or []:
        if tunnel.get('proto') == 'https' and tunnel['config']['addr'].endswith(f':{PORT}'):
            return tunnel['public_url']

    return None


def keep_tunnel() -> None:
    """Keep an ngrok tunnel to this server open the whole time it runs, so
    friends anywhere can join. Starts ngrok, and starts it again or reopens
    the tunnel if it goes away. An existing tunnel is reused, so the link
    survives server restarts."""

    ngrok = shutil.which('ngrok')

    if ngrok is None:
        print('ngrok is not installed, so there is no public link (see README).', flush=True)
        return

    process = None
    announced = None

    while True:
        url = public_url()

        if url is None:
            try:
                if ngrok_tunnels() is not None:
                    body = json.dumps({'name': f'pokerpilot-{PORT}', 'proto': 'http', 'addr': str(PORT)})
                    urlopen(Request(NGROK_API, body.encode(), {'Content-Type': 'application/json'}), timeout=5).close()
                elif process is None or process.poll() is not None:
                    process = subprocess.Popen(
                        [ngrok, 'http', str(PORT), '--log', 'false'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    )
            except OSError as error:
                print(f'ngrok: {error}', flush=True)
        elif url != announced:
            print(f'Public link (ngrok): {url}', flush=True)
            announced = url

        time.sleep(TUNNEL_CHECK_SECONDS)


@app.errorhandler(GameError)
def handle_game_error(error: GameError):
    return jsonify({'error': str(error)}), 400


@app.errorhandler(LeaderboardUnavailable)
def handle_leaderboard_error(error: LeaderboardUnavailable):
    return jsonify({'detail': str(error)}), 503


@app.get('/')
def index():
    # Opened on this PC or the Wi-Fi address: move to the public ngrok link,
    # so the address bar always shows the link friends can use. Requests
    # that came through ngrok carry X-Forwarded-For and are served as usual.
    local = request.host.rsplit(':', 1)[0] in ('localhost', '127.0.0.1', lan_address())

    if local and 'X-Forwarded-For' not in request.headers and (url := public_url()):
        return redirect(url + request.full_path.rstrip('?'))

    try:
        if get_user() is None:
            target = request.full_path.rstrip('?')
            return redirect(url_for('pokerpilot_auth.auth_page', next=target if target.startswith('/') else '/'))
    except Exception:
        app.logger.exception('Unable to check the account session.')
        return jsonify({'detail': 'Authentication storage is unavailable.'}), 503
    return send_from_directory(STATIC_DIR, 'index.html')


@app.get('/cards/deck.svg')
def card_deck_asset():
    return send_from_directory(CARD_ASSET_DIR, 'deck.svg', mimetype='image/svg+xml')


# The team's chat box (client/, built with Vite) talks to the chat-api relay
# on port 3000 through /chat-ws below; the page embeds it with the room's
# private chat id.
@app.get('/chat')
@app.get('/chat/')
@require_auth
def chat_index():
    return send_from_directory(CHAT_BUILD_DIR, 'index.html')


@app.get('/chat/<path:filename>')
def chat_asset(filename: str):
    return send_from_directory(CHAT_BUILD_DIR, filename)


@sock.route('/chat-ws')
def chat_relay(ws):
    """Pass chat traffic through to chat-api, so the chat works over the same
    address and port as the game (LAN, or a tunnel such as ngrok). Signed-in
    players only, like the game socket."""

    origin = request.headers.get('Origin')
    if origin and urlsplit(origin).netloc.lower() != request.host.lower():
        ws.close(1008, 'Cross-origin WebSocket rejected')
        return

    try:
        user = get_user(request.cookies.get(SESSION_COOKIE))
    except Exception:
        app.logger.exception('WebSocket authentication storage is unavailable.')
        ws.close(1011, 'Authentication storage unavailable')
        return
    if user is None:
        ws.close(1008, 'Authentication required')
        return

    try:
        upstream = simple_websocket.Client.connect(
            f"{CHAT_API_URL}?room={quote(request.args.get('room', ''))}"
            f"&name={quote(request.args.get('name', 'Player'))}"
        )
    except (OSError, simple_websocket.ConnectionError):
        return

    def forward_replies():
        try:
            while True:
                ws.send(upstream.receive())
        except ConnectionClosed:
            ws.close()

    threading.Thread(target=forward_replies, daemon=True).start()

    try:
        while True:
            upstream.send(ws.receive())
    except ConnectionClosed:
        pass
    finally:
        upstream.close()


@app.get('/api/info')
def info():
    address = lan_address()

    return jsonify({'lan_url': f'http://{address}:{PORT}' if address else None, 'public_url': public_url()})


@app.post('/api/rooms')
@require_auth
@require_csrf
def create_room():
    payload = request.get_json(silent=True) or {}
    register_leaderboard_player(g.auth_user)

    with rooms_lock:
        prune()

        if len(rooms) >= MAX_ROOMS:
            raise GameError('The server is full. Try again later.')

        code = ''.join(secrets.choice(CODE_LETTERS) for _ in range(CODE_LENGTH))

        while code in rooms:
            code = ''.join(secrets.choice(CODE_LETTERS) for _ in range(CODE_LENGTH))

        room = Room(code)
        room.gameplay = GameplayRecorder(code)
        room.on_results_ready = lambda: persist_room_results(room)
        token = room.join(payload.get('name') or g.auth_user['username'], account_id=g.auth_user['id'])
        rooms[code] = room

    return jsonify({'code': code, 'token': token})


@app.post('/api/rooms/join')
@require_auth
@require_csrf
def join_room():
    payload = request.get_json(silent=True) or {}

    with rooms_lock:
        room = find_room(payload.get('code'))

    register_leaderboard_player(g.auth_user)
    return jsonify({'code': room.code, 'token': room.join(
        payload.get('name') or g.auth_user['username'], account_id=g.auth_user['id']
    )})


@app.get('/api/leaderboard')
@require_auth
def leaderboard():
    register_leaderboard_player(g.auth_user)
    persist_all_room_results(required=True)

    try:
        return jsonify(leaderboard_store.standings(g.auth_user['id']))
    except Exception as error:
        app.logger.exception('Leaderboard standings could not be loaded.')
        raise LeaderboardUnavailable(
            'Leaderboard storage is unavailable. Check the database and retry.'
        ) from error


@sock.route('/ws')
def play(ws):
    """One connection per browser tab. The client sends commands; the room
    pushes the whole state to everyone after every change."""

    token = request.args.get('token', '')
    origin = request.headers.get('Origin')
    if origin and urlsplit(origin).netloc.lower() != request.host.lower():
        ws.close(1008, 'Cross-origin WebSocket rejected')
        return

    try:
        user = get_user(request.cookies.get(SESSION_COOKIE))
    except Exception:
        app.logger.exception('WebSocket authentication storage is unavailable.')
        ws.close(1011, 'Authentication storage unavailable')
        return
    if user is None:
        ws.close(1008, 'Authentication required')
        return

    with rooms_lock:
        room = rooms.get(request.args.get('code', '').upper())

    player = room.players.get(token) if room is not None else None
    if room is None or player is None or player.left or not player_belongs_to_user(player, user):
        ws.send(json.dumps({'type': 'gone', 'message': 'That room has closed.'}))
        return

    room.connect(token, ws)

    try:
        while True:
            try:
                try:
                    current = get_user(request.cookies.get(SESSION_COOKIE))
                except Exception:
                    current = None
                if current is None or not player_belongs_to_user(player, current):
                    ws.close(1008, 'Authentication expired')
                    break
                raw_message = ws.receive(timeout=15)
                if raw_message is None:
                    continue
                message = json.loads(raw_message)
                kind = message.get('type')

                if kind == 'action':
                    room.act(token, message.get('action'), message.get('amount'))
                elif kind == 'advice':
                    ws.send(json.dumps({
                        'type': 'advice',
                        **multiplayer_advice(room, player.seat),
                    }))
                elif kind == 'start':
                    room.start_game(token)
                elif kind == 'settings':
                    room.update_settings(token, message.get('mode'), message.get('difficulty'))
                elif kind == 'seats':
                    room.resize(token, message.get('count'))
                elif kind == 'add_ai':
                    room.add_ai(token, message.get('seat'))
                elif kind == 'remove_ai':
                    room.remove_ai(token, message.get('seat'))
                elif kind == 'rebuy':
                    room.rebuy(token)
                elif kind == 'restart':
                    room.restart(token)
                elif kind == 'leave':
                    room.leave(token)
                    persist_room_results(room)
                    ws.send(json.dumps({'type': 'left'}))
                    break
                else:
                    raise GameError('Unknown message.')
                persist_room_results(room)
            except (GameError, ValueError, AttributeError, TypeError) as error:
                message = str(error) if isinstance(error, GameError) else 'Bad message.'
                ws.send(json.dumps({'type': 'error', 'message': message}))
    except ConnectionClosed:
        pass
    finally:
        persist_room_results(room)
        room.disconnect(ws)

        if room.empty and not room.pending_round_results and not (room.gameplay is not None and room.gameplay.pending):
            with rooms_lock:
                if rooms.get(room.code) is room:
                    room.close()
                    del rooms[room.code]


def close_logged_out_user(user):
    target = str(user['id'])
    with rooms_lock:
        connections = []
        for room in rooms.values():
            with room.lock:
                for ws, player_token in list(room.sockets.items()):
                    player = room.players.get(player_token)
                    if player is not None and str(player.account_id) == target:
                        connections.append((room, ws))
    for room, ws in connections:
        room.disconnect(ws)
        try:
            ws.close(1008, 'Signed out')
        except Exception:
            pass


add_logout_hook(app, close_logged_out_user)


if __name__ == '__main__':
    threading.Thread(target=keep_tunnel, daemon=True).start()
    # 0.0.0.0 lets phones and other computers on the same Wi-Fi connect.
    app.run(host=os.environ.get('HOST', '0.0.0.0'), port=PORT, threaded=True)
