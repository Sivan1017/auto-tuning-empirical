#!/usr/bin/env python

import os
import argparse
import pandas as pd
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--manifest",
        default="/data/ningran/autotuning-size-techniques/time_dataset/manifest.csv",
    )
    p.add_argument(
        "--out_dir",
        default="examples/data_preprocess",
        help="输出 CSV 的目录",
    )
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.read_csv(args.manifest)
    print(f"[info] Loaded {len(df)} records from {args.manifest}")
    print(f"[info] Sources: {df['source'].value_counts().to_dict()}")

    train_parts = []
    val_parts_by_source = {}
    test_parts = []
    for source, sub in df.groupby("source"):
        n = len(sub)
        idx = rng.permutation(n)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)
        sub_shuffled = sub.iloc[idx].reset_index(drop=True)
        train_parts.append(sub_shuffled.iloc[:n_train])
        val_parts_by_source[source] = sub_shuffled.iloc[n_train : n_train + n_val]
        test_parts.append(sub_shuffled.iloc[n_train + n_val :])
        print(
            f"  {source}: total={n}, train={n_train}, val={n_val}, "
            f"test={n - n_train - n_val}"
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    def to_compiler_schema(part_df):
        rows = []
        for _, r in part_df.iterrows():
            filename = f"{r['name']}.ll"
            rows.append({"Filename": filename, "PassSequence": "[]", "OverOz": 0.0})
        return pd.DataFrame(rows)

    os.makedirs(args.out_dir, exist_ok=True)

    train_out = to_compiler_schema(train_df)
    train_csv = os.path.join(args.out_dir, "time-train.csv")
    train_out.to_csv(train_csv, index=False)
    print(f"[ok] Wrote train: {len(train_out)} → {train_csv}")

    test_out = to_compiler_schema(test_df)
    test_csv = os.path.join(args.out_dir, "time-test.csv")
    test_out.to_csv(test_csv, index=False)
    print(f"[ok] Wrote test : {len(test_out)} → {test_csv}")

    src_alias = {"cfsat-github-v0": "cfsat", "formai": "formai", "codecontest": "codecontest"}
    for source, sub in val_parts_by_source.items():
        alias = src_alias.get(source, source.replace("-", "_"))
        out = to_compiler_schema(sub)
        out_csv = os.path.join(args.out_dir, f"time-val-{alias}.csv")
        out.to_csv(out_csv, index=False)
        print(f"[ok] Wrote val-{alias}: {len(out)} → {out_csv}")


if __name__ == "__main__":
    main()
