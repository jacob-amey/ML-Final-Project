# LeafCheck regional CNN research

## Regional regression checks

Use a Git clone of the regional branch so the test fixture can record its revision. With the research dependencies installed, run `python -m unittest discover -s tests -p 'test_regional*.py'`. These tests exercise small fixtures. The historical 177-label resume checks also need a writable runs/final177 directory and the original processed data and caches, including data/processed/leafcheck177_final/class_to_idx.json. To run the current four-member app, use [LeafCheck](https://github.com/jacob-amey/LeafCheck).
