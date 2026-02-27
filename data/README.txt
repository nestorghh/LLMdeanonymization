This directory contains the Reddit dataset collected for the experiments.

Files are excluded from git via .gitignore because they may contain personal
information. You must collect your own dataset using:

    python src/data_collector.py --output data/reddit_dataset.jsonl
