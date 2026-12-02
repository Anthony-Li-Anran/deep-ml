def treatment_effect(hospitals):
    # hospitals: one row per hospital, [treated_recovered, treated_total, untreated_recovered, untreated_total] (a list of lists)
    # return how much the treatment changes the recovery rate, e.g. 0.1 for 10 points better, -0.1 for worse
    effect = 0.0
    total = 0

    for tr, tn, ur, un in hospitals:
        if tn == 0 or un == 0:
            continue

        weight = tn + un
        effect += weight * (tr / tn - ur / un)
        total += weight

    return effect / total if total else 0.0
