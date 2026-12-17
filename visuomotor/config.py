"""Paths and constants of the visuomotor dataset, from config.py of slearn.

VISUOMOTOR_ROOT environment variable: the folder of the dataset, with bids_data/ (the BIDS dataset; every script writes
its results in bids_data/derivatives) and all_logs/.
"""
import os
from pathlib import Path

HOME = Path(os.environ.get('VISUOMOTOR_ROOT', '/path/to/slearn_dataset'))
BIDS = HOME / 'bids_data'

SESS = ['01', '02']

SUBJS = [
        'sub-02',
        'sub-03',
        'sub-05',
        'sub-06',
        'sub-07',
        'sub-08',
        'sub-09',
        'sub-10',
        'sub-11',
        'sub-12',
        'sub-13',
        'sub-14',
        'sub-17',
        'sub-18',
        'sub-19',
        'sub-21',
        'sub-22',
        'sub-23',
        'sub-24',
        'sub-25',
        'sub-26',
        'sub-27',
        'sub-28',
        'sub-29',
        'sub-30',
        'sub-31',
        'sub-32',
        'sub-33',
        'sub-34',
        'sub-35',
        'sub-36',
        'sub-37'
        ]

# random events
EVENTS_RD = [21, 22, 23, 24, 25]

# sequence events
EVENTS_SEQ = [41, 42, 43, 44, 45,       # deterministic
              51, 52, 53, 54, 55,       # high_prob
              61, 62, 63, 64, 65,       # medium_prob
              71, 72, 73, 74, 75,       # low_prob
              81, 82, 83, 84, 85]       # pseudo-random

SEQ_LABELS = ["deterministic",
              "high_prob",
              "medium_prob",
              "low_prob",
              "pseudo-random"]
