"""Record authenticated human actions and settled hands in the existing database.

One recorder per live game; caller holds the game's lock. Failed transactions
remain queued for retry. Unique keys prevent double-counting on retry.
"""
from datetime import datetime, timezone
import logging
from uuid import uuid4

from backend.auth import connect

log = logging.getLogger(__name__)
STREETS = ('Preflop', 'Flop', 'Turn', 'River')
ACTION_SQL = """
INSERT INTO pokerpilot.player_action_events
(game_id, room_code, hand_number, action_index, user_id, room_mode,
 seat_index, players_in_hand, street, action, raise_to_cents,
 to_call_cents, pot_before_cents, stack_before_cents, is_timeout, occurred_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (game_id, hand_number, action_index) DO NOTHING
"""
HAND_SQL = """
INSERT INTO pokerpilot.player_hand_results
(game_id, room_code, hand_number, seat_index, user_id, room_mode,
 vpip, pfr, aggressive_actions, calls, faced_bets, folds_to_bet, won,
 net_cents, stack_start_cents, stack_end_cents, completed_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (game_id, hand_number, seat_index) DO NOTHING
"""


class GameplayRecorder:
    def __init__(self, room_code, owner_id=None):
        self.game_id = uuid4()
        self.room_code = room_code
        self.owner_id = owner_id
        self.actions = []
        self.hands = []
        self.players = {}
        self.hand_number = 0
        self.finished = False

    @property
    def pending(self):
        return bool(self.actions or self.hands)

    def begin(self, hand_number, mode, users, stacks):
        self.hand_number = hand_number
        self.mode = mode
        self.action_index = 0
        self.finished = False
        self.players = {
            seat: dict(user_id=int(user), start=int(stacks[seat]), vpip=False,
                       pfr=False, aggressive=0, calls=0, faced=0, folds=0)
            for seat, user in users.items() if user is not None
        }

    def capture(self, state, order, seat, action, amount=None, is_timeout=False):
        """Snapshot pre-action state. Enqueue only after the engine accepts it."""
        if seat not in self.players:
            return None
        to_call = int(state.checking_or_calling_amount)
        street = int(state.street_index)
        kind = ('call' if to_call else 'check') if action == 'check_call' else action
        if action == 'raise' and max(state.bets) == 0:
            kind = 'bet'
        return (seat, street, kind, int(amount) if action == 'raise' else None,
                to_call, int(state.total_pot_amount),
                int(state.stacks[order.index(seat)]),
                sum(bool(active) for active in state.statuses),
                bool(is_timeout), datetime.now(timezone.utc))

    def accept(self, event):
        if event is None:
            return
        seat, street, kind, amount, to_call, pot, stack, players, timeout, at = event
        p = self.players[seat]
        self.action_index += 1
        self.actions.append((self.game_id, self.room_code, self.hand_number,
                             self.action_index, p['user_id'], self.mode, seat,
                             players, STREETS[street], kind, amount, to_call,
                             pot, stack, timeout, at))
        if street == 0 and kind in ('call', 'bet', 'raise'):
            p['vpip'] = True
        if street == 0 and kind in ('bet', 'raise'):
            p['pfr'] = True
        if kind in ('bet', 'raise'):
            p['aggressive'] += 1
        if kind == 'call':
            p['calls'] += 1
        if street > 0 and to_call > 0:
            p['faced'] += 1
            if kind == 'fold':
                p['folds'] += 1

    def finish(self, state, order):
        if self.finished:
            return
        self.finished = True
        at = datetime.now(timezone.utc)
        for seat, p in self.players.items():
            i = order.index(seat)
            net = int(state.payoffs[i])
            self.hands.append((self.game_id, self.room_code, self.hand_number,
                               seat, p['user_id'], self.mode, p['vpip'], p['pfr'],
                               p['aggressive'], p['calls'], p['faced'], p['folds'],
                               net > 0, net, p['start'], int(state.stacks[i]), at))

    def flush(self):
        if not self.pending:
            return True
        try:
            with connect() as db:
                with db.cursor() as cur:
                    if self.actions:
                        cur.executemany(ACTION_SQL, self.actions)
                    if self.hands:
                        cur.executemany(HAND_SQL, self.hands)
        except Exception:
            log.exception('Gameplay telemetry write failed; retaining pending records.')
            return False
        self.actions.clear()
        self.hands.clear()
        return True
