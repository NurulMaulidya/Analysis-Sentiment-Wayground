"""Pembagian ulasan yang menjaga seluruh versi reviewId di partisi yang sama."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split


def review_groups(frame):
    if "reviewId" not in frame:
        return None
    review_ids = frame["reviewId"].fillna("").astype(str).str.strip()
    if not review_ids[review_ids.ne("")].duplicated().any():
        return None
    codes, distinct = pd.factorize(review_ids.mask(review_ids.eq("")))
    missing = codes < 0
    codes[missing] = len(distinct) + np.arange(missing.sum())
    return codes


def cv_review_folds(frame, labels, *, n_splits, seed):
    groups = review_groups(frame)
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(frame, labels, groups))


def split_review_rows(frame, labels, *, test_size, seed, stratify):
    groups = review_groups(frame)
    if groups is None:
        train, holdout = train_test_split(frame, test_size=test_size, random_state=seed,
                                          stratify=labels if stratify else None)
        return train, holdout, "train_test_split"

    if stratify:
        expected = labels.value_counts(normalize=True)
        folds = cv_review_folds(frame, labels, n_splits=max(2, round(1 / test_size)), seed=seed)
        train, holdout = min(folds, key=lambda pair: (
            int(labels.iloc[pair[1]].nunique() < len(expected)),
            abs(len(pair[1]) / len(frame) - test_size),
            float((labels.iloc[pair[1]].value_counts(normalize=True).reindex(expected.index, fill_value=0)
                   - expected).abs().sum()),
        ))
        method = "StratifiedGroupKFold"
    else:
        train, holdout = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(frame, labels, groups))
        method = "GroupShuffleSplit"
    return frame.iloc[train], frame.iloc[holdout], method


def shared_review_ids(development, holdout):
    if "reviewId" not in development or "reviewId" not in holdout:
        return set()
    left, right = (set(frame["reviewId"].fillna("").astype(str).str.strip()) for frame in (development, holdout))
    return (left & right) - {""}


def rebind_review_split(canonical, development, holdout, *, allow_cleaning_changes=False):
    """Pertahankan partisi ulasan lama, termasuk saat hasil cleaning berubah."""
    keys = ["reviewId", "content"]
    if any(not set(keys).issubset(frame.columns) for frame in (canonical, development, holdout)):
        return None
    current = pd.MultiIndex.from_frame(canonical[keys].fillna("").astype(str))
    previous = pd.MultiIndex.from_frame(pd.concat([development[keys], holdout[keys]]).fillna("").astype(str))
    if not current.is_unique or not previous.is_unique:
        return None
    positions = current.get_indexer(previous)
    if not allow_cleaning_changes and (len(current) != len(previous) or (positions < 0).any()):
        return None
    train_positions = positions[:len(development)]
    test_positions = positions[len(development):]
    train = canonical.iloc[train_positions[train_positions >= 0]]
    test = canonical.iloc[test_positions[test_positions >= 0]]
    if allow_cleaning_changes:
        if train.empty or test.empty:
            return None
        added = canonical.iloc[np.flatnonzero(~current.isin(previous))]
        previous_holdout_ids = holdout["reviewId"].fillna("").astype(str).str.strip()
        is_holdout = added["reviewId"].fillna("").astype(str).str.strip().isin(previous_holdout_ids[previous_holdout_ids.ne("")])
        train = pd.concat([train, added.loc[~is_holdout]])
        test = pd.concat([test, added.loc[is_holdout]])
    return None if shared_review_ids(train, test) else (train, test)
