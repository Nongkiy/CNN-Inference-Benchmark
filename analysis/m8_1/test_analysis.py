"""Synthetic arithmetic and validation tests; no original data mutations."""
import math
import unittest
from analyze import aggregate, run_stats


class AnalysisTests(unittest.TestCase):
    def test_known_units_sd_throughput_and_drift(self):
        s = run_stats([i/1000 for i in range(1,101)], 2)
        self.assertAlmostEqual(s['mean_ms'],50.5)
        self.assertAlmostEqual(s['median_ms'],50.5)
        self.assertAlmostEqual(s['sample_sd_ms'],math.sqrt(100*101/12))
        self.assertAlmostEqual(s['throughput_images_s'],200/5.05)
        self.assertAlmostEqual(s['first10_mean_ms'],5.5)
        self.assertAlmostEqual(s['last10_mean_ms'],95.5)
        self.assertAlmostEqual(s['drift_percent'],100*(95.5/5.5-1))

    def test_equal_weights_and_pooled_throughput(self):
        rows=[]
        for b in (1,2,3):
            rows.append(dict(block=b,config='test',mode='cpu',threads=1,batch=2,
                             **run_stats([b/100]*100,2)))
        a=aggregate(rows[::-1])
        self.assertEqual(a['independent_runs'],3)
        self.assertAlmostEqual(a['mean_of_run_means_ms'],20)
        self.assertAlmostEqual(a['between_run_sample_sd_ms'],10)
        self.assertAlmostEqual(a['between_run_cv_percent'],50)
        self.assertAlmostEqual(a['range_run_means_ms'],20)
        self.assertAlmostEqual(a['median_of_three_run_medians_ms'],20)
        self.assertAlmostEqual(a['pooled_throughput_images_s'],100)
        self.assertNotAlmostEqual(a['pooled_throughput_images_s'],sum(r['throughput_images_s'] for r in rows)/3)

    def test_all_samples_retained_and_order_sensitive_drift(self):
        values=[.01]*99+[1.0]
        a=run_stats(values,1); b=run_stats(values[::-1],1)
        self.assertEqual(a['sample_count'],100)
        self.assertEqual(a['max_ms'],1000)
        self.assertAlmostEqual(a['mean_ms'],19.9)
        self.assertAlmostEqual(a['mean_ms'],b['mean_ms'])
        self.assertGreater(a['drift_percent'],0)
        self.assertLess(b['drift_percent'],0)

    def test_invalid_samples_rejected(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): run_stats([.01]*99+[value],1)

    def test_missing_or_duplicate_replication_rejected(self):
        for blocks in ((1,2),(1,1,3),(1,2,3,3)):
            with self.assertRaises(ValueError): aggregate([{'block':b} for b in blocks])


if __name__ == '__main__':
    unittest.main(verbosity=2)
