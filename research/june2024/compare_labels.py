from pathlib import Path
import sys
import pandas as pd

categories = ['clear','partial','not_visible','uncertain']
def read(path):
    frame = pd.read_csv(path, index_col='key',encoding='utf-8-sig')
    if not frame.index.is_unique or not frame.visual.isin(categories).all():
        raise ValueError('Есть повторы, пропуски или неизвестные оценки')
    return frame.visual

first = read(Path(__file__).parent/'data/full/labels.csv')
second = read(sys.argv[1])
if set(first.index) != set(second.index):
    raise ValueError('Нужны все исходные 154 фрагмента')
table = pd.crosstab(first.rename('initial'),second.reindex(first.index).rename('repeat')).reindex(index=categories,columns=categories,fill_value=0)
observed = table.to_numpy().trace()/len(first)
expected = table.sum(axis=0).dot(table.sum(axis=1))/len(first)**2
print(table)
print('Agreement',observed,'Cohen kappa',(observed-expected)/(1-expected))
