"""GeoTextGraph: DBpedia entity embeddings from Qwen3 text vectors and a relation-aware graph transformer.

Install once from the repository root with `pip install -e .` (or set PYTHONPATH=src), then
run the scripts as modules from the repository root, e.g. `python -m geotextgraph.data.graph`.

    data/      download DBpedia, build entity texts, graphs and the Kaggle dataset
    embed/     embed entity texts with Qwen3-Embedding-0.6B
    model/     graph transformer, ComplEx decoder and geographic encodings
    train/     link-prediction training (US/Europe) and joint Qwen + GNN training (world)
    evaluate/  location regressors, flooding ablation and GeoRDF2Vec references
"""
