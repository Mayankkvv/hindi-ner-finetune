| Rule | What it does | Train: removed | Train: flagged alone |
|---|---|---:|---:|
| P1_empty_row | Row has no tokens after cleaning. | 0 | n/a |
| P2_test_exact | Sentence is identical to a test sentence (leak). | 20 | n/a |
| P3_test_normalised | Sentence matches a test sentence after normalisation, but not exactly (near-duplicate leak). | 61 | n/a |
| P4_duplicate | Exact repeat of an earlier sentence in the same split (first copy kept). | 22,605 | n/a |
| Q1_broken_bio | An I- tag that does not continue an entity of the same type. | 3,732 | 3,732 |
| Q2_adjacent_same_type | Two entities of the same type directly next to each other. | 31,215 | 32,592 |
| Q3_start_function_or_punct_nonPER | ORG/LOC entity starts with a function word or punctuation. | 3,185 | 6,779 |
| Q4_start_honorific_nonPER | ORG/LOC entity starts with an honorific (except 'श्री लंका' = Sri Lanka). | 730 | 821 |
| Q5_start_punct_PER | PER entity starts with punctuation. | 275 | 537 |
| Q6_end_function_punct_or_honorific | Entity ends with a function word, punctuation or an honorific. | 10,451 | 24,425 |
| Q7_no_letters | Entity text contains no letters (digits or punctuation only). | 196 | 717 |
| Q8_minority_type | Entity string whose type disagrees with a >=90% majority seen >=30 times in train. | 11,842 | 13,218 |
| Q9_missed_entity | O-tagged token that is inside an entity >=97% of its >=100 train occurrences. | 2,077 | 2,546 |
| Q10_non_hindi_sentence | Fewer than half of the tokens contain a Devanagari character. | 8,552 | 9,140 |
| Q11_violation_after_honorific_fix | The honorific fix itself left a rule violation. | 6 | 0 |
