# Retrieval Basics

> Sample document written for this project's demo. It is illustrative
> sample data, not a reference text.

Retrieval-augmented generation, or RAG, answers a question in two steps.
First, a retriever searches a document collection for the passages most
relevant to the question. Second, a generator writes an answer grounded in
those passages instead of relying only on what a model memorised during
training.

Chunking is the step that splits long documents into smaller passages
before indexing. Chunking helps retrieval because a short passage about one
topic matches a specific question more precisely than an entire document
that mixes many topics. Overlapping neighbouring chunks keeps an idea that
straddles a boundary findable from either side.

Citing sources matters because the reader can verify every claim. When an
answer cites the exact chunk it came from, a wrong or outdated passage is
easy to spot and fix, which makes the system trustworthy enough to use for
real documentation.
