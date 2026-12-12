"""Illustrative resource coverage assumptions, not measured Iraqi sector statistics.
Percent of resource requirement available for incremental capacity. Editable per project.
"""
RESOURCE_FIELDS = ('electricity', 'gas', 'water', 'labor')
RESOURCE_BASELINE = {
    'S01': (65, 80, 50, 85),  # agriculture: water availability
    'S02': (85, 90, 85, 80),  # oil: relatively reliable dedicated supply
    'S03': (65, 75, 65, 75),
    'S04': (55, 85, 45, 75),  # existing food training case
    'S05': (60, 85, 65, 65),
    'S06': (60, 35, 50, 80),  # existing chemicals training case
    'S07': (65, 95, 90, 60),  # existing pharmaceutical training case
    'S08': (50, 60, 55, 70),
    'S09': (55, 85, 85, 40),  # existing engineering training case
    'S10': (65, 90, 85, 60),
    'S11': (55, 65, 60, 80),
    'S12': (70, 65, 60, 80),
    'S13': (75, 85, 75, 85),
    'S14': (75, 85, 85, 85),
    'S15': (80, 90, 90, 85),
}

def replace_unconstrained_rows(config):
    """Explicit opt-in migration: change only rows with all four resources at 100."""
    out = config.copy(deep=True)
    for i, row in out.iterrows():
        if all(row[k] == 100 for k in RESOURCE_FIELDS):
            out.loc[i, list(RESOURCE_FIELDS)] = RESOURCE_BASELINE[row['code']]
    return out
