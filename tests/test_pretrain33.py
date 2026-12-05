import tempfile, unittest
from pathlib import Path
from model import UnicodeHybrid
from pretrain33 import TRAIN,TEST,source_data

class CorpusTests(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(TRAIN)&set(TEST))
    def test_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'a.py').write_text('"""'+('hello world '*20)+'"""\npass\n')
            t=UnicodeHybrid([],[]); data=source_data(root,('a',),t,16)
            for rows in data.values():
                self.assertEqual(rows.shape[1],17)
                self.assertGreater(len(rows),0)
