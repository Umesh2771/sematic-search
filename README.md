# Semantic Search — Custom Embedding Model
Project Demo:https://drive.google.com/file/d/1W-s1jfE72Gu__OWiAYFAc3QLN0WRoXKb/view?usp=drive_link
## Project Structure
```
semantic-search/
├── data/
│   ├── raw/                  # original corpus
│   └── processed/            # cleaned chunks + triplets
├── models/
│   └── fine_tuned/           # saved checkpoints
├── src/
│   ├── data_prep.py          # Step 2: corpus loading, cleaning, triplets
│   ├── evaluate.py           # Step 3 & 6: metrics — NDCG, MRR, Recall@K
│   ├── train.py              # Step 4: fine-tuning with contrastive learning
│   ├── index.py              # Step 5: FAISS vector index + hybrid search
│   └── compare.py            # Step 6: before/after comparison + chart
├── app/
│   └── streamlit_app.py      # Step 7: interactive search demo
├── results/                  # saved metrics and plots
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Run Order
```bash
# 1. Prepare data and generate triplets
python src/data_prep.py

# 2. Evaluate baseline (before fine-tuning)
python src/evaluate.py

# 3. Fine-tune the model
python src/train.py

# 4. Build FAISS index
python -c "
from src.index import SemanticIndex
idx = SemanticIndex('models/fine_tuned')
corpus = open('data/processed/corpus.txt').read().splitlines()
idx.build(corpus)
idx.save()
"

# 5. Compare models (generates results/comparison.png)
python src/compare.py

# 6. Launch demo
streamlit run app/streamlit_app.py
```
