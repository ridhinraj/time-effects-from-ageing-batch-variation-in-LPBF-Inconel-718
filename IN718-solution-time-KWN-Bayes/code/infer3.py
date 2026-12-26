"""Refinement round of the joint fit: same likelihood as infer2, widened prior box,
surrogates retrained with active-learning runs near the Stage-1 posterior."""
import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer, infer2

infer.SHARED[1] = ('Q', 'U', 110., 280.)
infer.SHARED[2] = ('sigma', 'U', 0.04, 0.16)
infer.SHARED[4] = ('Tsolv', 'U', 880., 1000.)
infer.SHARED[5] = ('logN0', 'U', 17., 27.)
infer.SHARED[6] = ('x0', 'U', 0.042, 0.056)
infer.EXTRA['M0'] = [('dT_B', 'U', -45., 45.)]
infer2.LIT_PARAMS[:] = [('logN0_DA', 'U', 17., 27.), ('x0_DA', 'U', 0.040, 0.058),
                        ('logN0_W', 'U', 17., 27.), ('x0_W', 'U', 0.040, 0.058)]

if __name__ == '__main__':
    a = sys.argv
    infer2.run(a[1], a[2], a[3], a[4], int(a[5]), int(a[6]), a[7] != 'lit')
