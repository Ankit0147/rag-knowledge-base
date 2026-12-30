# TF-IDF Explained

> Sample document written for this project's demo. It is illustrative
> sample data, not a reference text.

TF-IDF measures how important a word is to one document within a
collection. It multiplies term frequency, how often the word appears in the
document, by inverse document frequency, which is high for rare words and
low for words that appear everywhere.

Because common words get low weight, TF-IDF matching focuses on the
distinctive words in a question. A query about "chunking" will rank a
passage that mentions chunking several times above a passage that only
shares generic words with the query.

TF-IDF is a keyword method, so it cannot match synonyms. A question asking
about "splitting documents" will not match a passage that only says
"chunking". Embedding models fix that gap by matching meaning instead of
exact words, at the cost of a model dependency.
