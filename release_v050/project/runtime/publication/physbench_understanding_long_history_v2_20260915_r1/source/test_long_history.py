import unittest
from long_history_support import slot_for,select_rows,stage_for

class SamplingTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertIsNone(slot_for(11));self.assertEqual(slot_for(12),0)
        self.assertEqual(slot_for(49),0);self.assertEqual(slot_for(50),1)
        self.assertEqual(slot_for(199),3);self.assertEqual(slot_for(200),4)
        self.assertEqual(slot_for(499),9);self.assertIsNone(slot_for(500))
    def test_first_natural_only(self):
        rows=[{'pair':{'episode_identity_sha256':'a'},'long_history':{'slot':slot_for(x),'action_count':x}} for x in [12,30,52,105,240,260]]
        self.assertEqual([r['long_history']['action_count'] for r in select_rows(rows)],[12,52,105,240,260])
    def test_no_terminal_carryforward(self):
        rows=[{'pair':{'episode_identity_sha256':'a'},'long_history':{'slot':0,'action_count':12}}]
        self.assertEqual(len(select_rows(rows)),1)
    def test_phase(self):
        self.assertEqual([stage_for(x) for x in [12,100,200]],['early','middle','late'])

if __name__=='__main__':unittest.main()
