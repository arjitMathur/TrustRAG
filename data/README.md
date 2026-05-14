# Data Files

The full SQuAD dataset files are **not included** in the repository due to their size (~90 MB total). To regenerate them:

## 1. Download SQuAD v1.1

```bash
# Download the dev set (4.8 MB)
curl -L -o data/dev-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
```

## 2. Convert to CSV

```bash
python utils/convert_squad.py --input data/dev-v1.1.json --output data/squad_dev.csv
```

## 3. Extract contexts

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/squad_dev.csv')
contexts = df['context'].drop_duplicates().tolist()
with open('data/squad_dev_contexts.txt', 'w', encoding='utf-8') as f:
    f.write('\n\n'.join(contexts))
print(f'Wrote {len(contexts)} unique contexts')
"
```

## Included sample files

- `sample_contexts.txt` — 10 short paragraphs for smoke testing
- `sample_qa.csv` — 5 QA rows matching the sample contexts

These let you verify the pipeline works without downloading SQuAD.
