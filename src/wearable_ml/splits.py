"""Participant-level partitions, frozen before window construction."""

import numpy as np


def partition(frame, cfg):
    policy = cfg.validation
    subjects = frame.drop_duplicates("subject").set_index("subject").sort_index()
    all_ids = set(subjects.index)
    test = set()
    by_site = policy.method == "loio"
    key = "site" if by_site else "subject"
    if (subjects.split != "").any():
        if policy.holdout_fraction or policy.holdout_sites or policy.holdout_subjects:
            raise ValueError("An input split cannot be overridden")
        test = set(subjects.index[subjects.split == "test"])
        if not test:
            raise ValueError("No test subjects")
    elif policy.holdout_sites:
        if set(policy.holdout_sites) - set(subjects.site):
            raise ValueError("Unknown holdout site")
        test = set(subjects.index[subjects.site.isin(policy.holdout_sites)])
    elif policy.holdout_subjects:
        test = set(policy.holdout_subjects)
        if test - all_ids:
            raise ValueError("Unknown holdout subject")
    elif policy.holdout_fraction:
        groups = sorted(set(subjects.site) if by_site else all_ids)
        selected = (
            np.random.default_rng(cfg.seed)
            .permutation(groups)[: max(1, round(len(groups) * policy.holdout_fraction))]
            .tolist()
        )
        test = set(subjects.index[subjects.site.isin(selected)]) if by_site else set(selected)
    dev = sorted(all_ids - test)
    if by_site and (
        set(subjects.loc[dev, "site"]) & set(subjects.loc[sorted(test), "site"])
        or "unknown" in set(subjects.site)
    ):
        raise ValueError("LOIO requires known sites and site-disjoint holdout")
    units = subjects.loc[dev].reset_index()
    groups = sorted(units[key].unique())
    folds = policy.folds if policy.method == "grouped" else len(groups)
    if not 2 <= folds <= len(groups):
        raise ValueError(f"Need at least {max(2, folds)} development groups")
    if policy.method == "grouped":
        groups = np.random.default_rng(cfg.seed).permutation(groups)
    indices = []
    for group in np.array_split(groups, folds):
        validation = set(units.subject[units[key].isin(group)])
        indices.append({"train": sorted(set(dev) - validation), "validation": sorted(validation)})
    return {"development": dev, "test": sorted(test), "folds": indices}
