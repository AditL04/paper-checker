from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def similarity(a,b):

    v1 = model.encode(a)
    v2 = model.encode(b)

    score = np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2))

    return score


def grade(student,correct):

    sim = similarity(student,correct)

    if sim > 0.8:
        return 10
    elif sim > 0.6:
        return 7
    elif sim > 0.4:
        return 5
    else:
        return 2