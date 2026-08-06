# Evaluation Datasets

This directory contains evaluation datasets for benchmarking retrieval performance across technical AI/ML literature.

## Format Specification (`books_v1.json`)

```json
{
  "version": "books_v1",
  "questions": [
    {
      "id": "q001",
      "question": "What is batch normalization?",
      "expected_book": "book1",
      "expected_pages": [245, 246]
    }
  ]
}
```

- **`id`**: Unique string identifier for the evaluation query.
- **`question`**: Natural language technical question.
- **`expected_book`**: Basename of the PDF in `books/` (without `.pdf` extension).
- **`expected_pages`**: 1-based page numbers in the target document where relevant text resides.
