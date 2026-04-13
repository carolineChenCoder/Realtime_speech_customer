import sys
sys.path.insert(0, '.')
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('models/bge-small-zh-v1.5', device='cpu')

queries = [
    '酒店早餐在哪几点开门',
    '早餐几点开门',
    '几点开门',
]
candidates = [
    '早餐时间',
    '早餐供应时间',
    '早餐什么时候开始',
    '餐厅营业时间',
    '早餐时间是七点到十点',
]

q_vecs = model.encode(queries, normalize_embeddings=True)
c_vecs = model.encode(candidates, normalize_embeddings=True)

print('Query vs Candidate cosine similarity:')
for q, q_vec in zip(queries, q_vecs):
    print(f'  [{q}]')
    for c, c_vec in zip(candidates, c_vecs):
        sim = float(np.dot(q_vec, c_vec))
        print(f'    vs [{c}]: {sim:.4f}')
    print()