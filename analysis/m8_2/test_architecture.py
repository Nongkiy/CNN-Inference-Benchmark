import math
import unittest
from analyze_architecture import amdahl,fit,geometric,paired


class ArchitectureTests(unittest.TestCase):
    def test_pairing_not_ratio_of_aggregate_means(self):
        ratios=paired([2,8,18],[1,2,3])
        self.assertEqual(ratios,[2,4,6])
        self.assertAlmostEqual(geometric(ratios),48**(1/3))
        self.assertNotAlmostEqual(geometric(ratios),28/6)
        self.assertEqual(paired([1,2,3],[1,2,3]),[1,1,1])

    def test_efficiency_geometric_identity(self):
        ratios=[1.5,2,3]
        self.assertAlmostEqual(geometric([r/4 for r in ratios]),geometric(ratios)/4)

    def test_known_serial_fraction(self):
        for f in (.05,.3,.8):
            for ps in ((1,2,4,6),(1,2,4,6,8,12)):
                result=fit([(p,amdahl(p,f)) for p in ps])
                self.assertAlmostEqual(result['effective_f'],f,places=8)
                self.assertLess(result['rmse'],1e-7)

    def test_boundary_models(self):
        for f in (0,1):
            result=fit([(p,amdahl(p,f)) for p in (1,2,4,6)])
            self.assertEqual(result['effective_f'],f)
            self.assertEqual(result['rmse'],0)
            self.assertTrue(result['boundary'])

    def test_invalid_ratios(self):
        for values in ([],[0],[float('nan')],[-1]):
            with self.assertRaises(ValueError):geometric(values)
        with self.assertRaises(ValueError):paired([1,2],[1,2])


if __name__=='__main__':unittest.main(verbosity=2)
