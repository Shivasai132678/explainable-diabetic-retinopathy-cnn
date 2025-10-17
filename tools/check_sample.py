import os
from glob import glob
from PIL import Image
import numpy as np
import pandas as pd

sample_dir = os.path.join(os.path.dirname(__file__), '..', 'sample')
sample_dir = os.path.abspath(sample_dir)
print('Sample dir:', sample_dir)
label_df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'trainLabels.csv'))

files = sorted(glob(os.path.join(sample_dir, '*.jpeg')))
print(f'Found {len(files)} .jpeg files')

counts = {'read_fail':0, 'labeled':0, 'unlabeled':0}
shapes = []
for fp in files:
    name = os.path.splitext(os.path.basename(fp))[0]
    try:
        with Image.open(fp) as pil_im:
            im = pil_im.convert('L')
            arr = np.array(im)
    except Exception:
        counts['read_fail'] += 1
        continue
    shapes.append(arr.shape)
    row = label_df[label_df['image'] == name]
    if row.empty:
        counts['unlabeled'] += 1
    else:
        counts['labeled'] += 1

print('Counts:', counts)
if shapes:
    print('Unique shapes:', sorted(list(set(shapes))))
