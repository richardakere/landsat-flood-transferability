#!/usr/bin/env python3
"""Step 1 of the benchmark: cache all V4 train/val/test patches once (float16 memmaps, ~16 GB total).

Usage: python bench_cache.py [--zones Kogi,Anambra,Sokoto,Borno]
Re-running is safe: finished zone/splits are skipped.
"""
import argparse
from bench_common import build_cache, ZONES

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zones", default=",".join(ZONES))
    build_cache(p.parse_args().zones.split(","))
