import math
import unittest

import pandas as pd

from build_demo import ROOT, demo_data, train_and_evaluate


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = train_and_evaluate(pd.read_csv(ROOT / 'data/cleaned_dataset.csv', keep_default_na=False))
        cls.payload = demo_data(cls.fit)

    def test_default_cutoff_matches_the_report(self):
        counts = [0, 0, 0, 0]
        for score, label in self.payload['holdout']:
            counts[2 * label + int(score >= .5)] += 1
        self.assertEqual(counts, [902, 2, 10, 118])

    def test_explanations_reconstruct_model_scores(self):
        vec = self.fit['vectorizer']
        analyse = vec.build_analyzer()
        for message in ['Free free prize', 'Can you call after class?', '🤔', 'Get £50 now']:
            odds = self.payload['bias'] + sum(self.payload['terms'].get(word, 0) for word in analyse(message))
            expected = self.fit['model'].predict_proba(vec.transform([message]))[0, 1]
            self.assertAlmostEqual(1 / (1 + math.exp(-odds)), expected)
