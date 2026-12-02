from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import unittest

from backend.gameplay_store import ACTION_SQL, HAND_SQL, GameplayRecorder


def state(street=0, call=200, bets=(100, 200), stacks=(19900, 19800)):
    return SimpleNamespace(street_index=street, checking_or_calling_amount=call,
                           bets=bets, stacks=stacks, total_pot_amount=300,
                           statuses=(True, True), payoffs=(-200, 200))


class GameplayStoreTests(unittest.TestCase):
    def setUp(self):
        self.r = GameplayRecorder('TEST', owner_id=10)
        self.r.begin(1, 'pve', {0: 10}, {0: 20000, 1: 20000})

    def test_only_accepted_human_actions_and_per_hand_counts(self):
        self.assertIsNone(self.r.capture(state(), [0, 1], 1, 'check_call'))
        self.r.capture(state(), [0, 1], 0, 'raise', 400)  # not accepted
        self.assertFalse(self.r.pending)
        self.r.accept(self.r.capture(state(), [0, 1], 0, 'raise', 400))
        self.r.accept(self.r.capture(state(1, 0, (0, 0)), [0, 1], 0, 'raise', 200))
        self.r.accept(self.r.capture(state(2, 200), [0, 1], 0, 'fold', is_timeout=True))
        self.r.finish(state(2, stacks=(19800, 20200)), [0, 1])
        self.r.finish(state(2), [0, 1])
        self.assertEqual([row[9] for row in self.r.actions], ['raise', 'bet', 'fold'])
        self.assertEqual([row[3] for row in self.r.actions], [1, 2, 3])
        self.assertTrue(self.r.actions[-1][14])
        self.assertEqual(len(self.r.hands), 1)
        self.assertEqual(self.r.hands[0][6:16], (True, True, 2, 0, 1, 1, False, -200, 20000, 19800))

    def test_check_call_mapping_and_hand_reset(self):
        self.r.accept(self.r.capture(state(), [0, 1], 0, 'check_call'))
        self.r.finish(state(), [0, 1])
        self.r.begin(2, 'pve', {0: 10}, {0: 19800})
        self.r.accept(self.r.capture(state(1, 0, (0, 0)), [0, 1], 0, 'check_call'))
        self.r.finish(state(), [0, 1])
        self.assertEqual([row[9] for row in self.r.actions], ['call', 'check'])
        self.assertEqual([row[3] for row in self.r.actions], [1, 1])
        self.assertEqual(self.r.hands[1][6:12], (False, False, 0, 0, 0, 0))

    @patch('backend.gameplay_store.connect')
    def test_transaction_failure_retains_rows_and_success_clears(self, connect):
        self.r.accept(self.r.capture(state(), [0, 1], 0, 'check_call'))
        self.r.finish(state(), [0, 1])
        connect.side_effect = RuntimeError('offline')
        with self.assertLogs('backend.gameplay_store', level='ERROR'):
            self.assertFalse(self.r.flush())
        self.assertTrue(self.r.pending)
        connect.side_effect = None
        cur = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        cur.executemany.side_effect = None
        self.assertTrue(self.r.flush())
        self.assertFalse(self.r.pending)
        self.assertEqual(cur.executemany.call_count, 2)
        self.assertEqual(cur.executemany.call_args_list[0].args[0], ACTION_SQL)
        self.assertEqual(cur.executemany.call_args_list[1].args[0], HAND_SQL)
        self.assertEqual(ACTION_SQL.count('%s'), 16)
        self.assertEqual(HAND_SQL.count('%s'), 17)


if __name__ == '__main__':
    unittest.main()
