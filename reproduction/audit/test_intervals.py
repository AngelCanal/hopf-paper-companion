"""Small independent checks on the arithmetic used for the local sign bounds.

Run from the root with 'python reproduction/audit/test_intervals.py'.
"""
from fractions import Fraction
import random
import unittest
import mpmath as mp
import intervals as iv


class ArithmeticTests(unittest.TestCase):
    def contains(self, box, value):
        self.assertLessEqual(box.lo, value*iv.SCALE)
        self.assertGreaterEqual(box.hi, value*iv.SCALE)

    def test_exact_rationals(self):
        rng = random.Random(88)

        def sample():
            lo,hi = sorted(rng.randint(-7*iv.SCALE, 8*iv.SCALE) for _ in range(2))
            return iv.Box(lo,hi), [Fraction(n,iv.SCALE) for n in (lo,hi,rng.randint(lo,hi))]

        for _ in range(1000):
            a,X = sample()
            b,Y = sample()
            for x in X:
                for y in Y:
                    self.contains(a+b,x+y)
                    self.contains(a-b,x-y)
                    self.contains(a*b,x*y)
                    if b.lo*b.hi>0:
                        self.contains(a/b,x/y)
                    if a.lo>=0:
                        self.assertLessEqual(a.sqrt().lo**2, x*iv.SCALE**2)
                        self.assertGreaterEqual(a.sqrt().hi**2, x*iv.SCALE**2)

    def test_domains(self):
        with self.assertRaises(ArithmeticError):
            iv.Box(-1,1).inverse()
        with self.assertRaises(ArithmeticError):
            iv.Box(-1,1).sqrt()
        with self.assertRaises(ArithmeticError):
            iv.exp_pos(iv.real(6))
        with self.assertRaises(ArithmeticError):
            iv.log_small(iv.real(3))

    def test_transcendentals(self):
        with mp.workdps(105):
            for i in range(1,201):
                p = iv.SCALE*i//200
                a = iv.Box(p,p)
                self.contains(iv.exp_pos(a*5),mp.exp(5*mp.mpf(p)/iv.SCALE))
                self.contains(iv.log_small(a+1),mp.log(1+mp.mpf(p)/iv.SCALE))


if __name__=="__main__":
    unittest.main()
