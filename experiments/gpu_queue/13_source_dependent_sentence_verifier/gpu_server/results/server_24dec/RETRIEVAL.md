Dense retriever: BAAI/bge-m3. 92 sentence pairs of the real errors, top 3 article sentences.

| Verifier | Retrieval | Corrected words in the evidence | Err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|
| Sent | char n-gram TF-IDF (paper) | 58% | 46 / 29 | 0.61 | 63% |
| Sent | dense | 55% | 49 / 29 | 0.63 | 67% |
| Sent | hybrid (sum of ranks) | 57% | 45 / 26 | 0.63 | 62% |
| Sent | oracle (evidence of the corrected sentence, forced to hold a corrected word when the article has one; same for both versions) | 72% | 41 / 23 | 0.63 | 71% |
| Doc_sentence_input | char n-gram TF-IDF (paper) | 58% | 47 / 41 | 0.53 | 58% |
| Doc_sentence_input | dense | 55% | 50 / 41 | 0.54 | 61% |
| Doc_sentence_input | hybrid (sum of ranks) | 57% | 42 / 36 | 0.54 | 70% |
| Doc_sentence_input | oracle (evidence of the corrected sentence, forced to hold a corrected word when the article has one; same for both versions) | 72% | 46 / 39 | 0.54 | 76% |
