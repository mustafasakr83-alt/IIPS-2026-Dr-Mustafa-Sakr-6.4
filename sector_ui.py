import numpy as np
from model2 import validate
INDUSTRIAL_CODES=tuple(f'S{i:02d}' for i in range(4,12))
EN_NAMES=['Agriculture, fishing and forestry','Crude oil extraction','Other mining and quarrying','Food and beverages','Textiles, clothing and leather','Chemicals, petrochemicals and fertilizers','Pharmaceuticals and medical industries','Iron, steel and fabricated metals','Engineering and machinery','Electrical equipment and components','Construction materials and cement','Electricity and water','Construction','Transport, trade and hotels','Finance, real estate and public, social and personal services']
def industrial_indices(m):
    return np.array([m['codes'].index(k) for k in INDUSTRIAL_CODES],dtype=int)
def merge_sector_rows(m,c,edited,cols):
    if edited['code'].tolist()!=list(INDUSTRIAL_CODES): raise ValueError('Invalid industrial sector codes')
    out=c.copy(); out.loc[industrial_indices(m),cols]=edited[cols].to_numpy(float); validate(m,out); return out
