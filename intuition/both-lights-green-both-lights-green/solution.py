def chance_both(log):
    # log: a list of days, each [first_green, second_green]: 1 if that light was green that day, 0 if not
    # return the chance that both lights are green on a day
    return sum(a == 1 and b == 1 for a, b in log) / len(log)
