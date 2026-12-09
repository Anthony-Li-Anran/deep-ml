def combine(base_chance, clue_chances):
    # base_chance: chance it was the dog before any clue
    # clue_chances: chance it was the dog with each clue alone (same base)
    # return the chance it was the dog with all the clues
    if base_chance == 0:
        return 0.0
    if base_chance == 1:
        return 1.0

    prior_odds = base_chance / (1 - base_chance)

    combined_odds = prior_odds

    for q in clue_chances:
        if q == 0:
            return 0.0
        if q == 1:
            return 1.0

        clue_odds = q / (1 - q)
        likelihood_ratio = clue_odds / prior_odds

        combined_odds *= likelihood_ratio

    return combined_odds / (1 + combined_odds)