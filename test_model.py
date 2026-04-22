from sentence_transformers import SentenceTransformer 
from sklearn.metrics.pairwise import cosine_similarity 
base = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2") 
tuned = SentenceTransformer("models/fine_tuned") 
query = "company earnings increased" 
docs = ["The firm reported strong financial results this quarter", "Scientists discovered a new species in the Amazon", "Stock market profits rose sharply for the business"] 
for name, model in [("Pretrained", base), ("Fine-tuned", tuned)]: 
    embs = model.encode([query] + docs) 
    sims = cosine_similarity([embs[0]], embs[1:])[0] 
    print(f"{name}:") 
    for doc, s in zip(docs, sims): 
        print(f"  {s:.3f} | {doc}") 
