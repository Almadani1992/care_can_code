import numpy as np, glob, os
DT=np.dtype([('ts','<f8'),('id','<u4'),('dlc','u1'),('d','u1',8),('lab','u1'),('pad','u1',2)])
ROOT='bin_ctt'
VEH=['Impala','Silverado','Traverse','Forester']
def load(v,name): return np.fromfile(f'{ROOT}/{v}/{name}.bin',DT)
def files(v): return sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{ROOT}/{v}/*.bin'))
