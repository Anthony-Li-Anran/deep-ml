import numpy as np


def kaplan_meier(times, events):
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)

    event_times = np.sort(np.unique(times[events]))
    survival = []
    current = 1.0

    for t in event_times:
        at_risk = np.sum(times >= t)
        deaths = np.sum((times == t) & events)

        current *= 1.0 - deaths / at_risk
        survival.append(current)

    return event_times, np.asarray(survival, dtype=float)


def survival_at(t, event_times, survival):
    event_times = np.asarray(event_times)
    survival = np.asarray(survival)

    if len(event_times) == 0 or t < event_times[0]:
        return 1.0

    index = np.searchsorted(event_times, t, side="right") - 1
    return float(survival[index])


def log_rank(times, events, group):
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)
    group = np.asarray(group)

    pooled_event_times = np.sort(np.unique(times[events]))

    O1 = 0.0
    E1 = 0.0
    variance = 0.0

    for t in pooled_event_times:
        at_risk = times >= t
        deaths = (times == t) & events

        n = np.sum(at_risk)
        n1 = np.sum(at_risk & (group == 1))
        d = np.sum(deaths)
        d1 = np.sum(deaths & (group == 1))

        O1 += d1
        E1 += d * n1 / n

        if n > 1:
            variance += (
                d
                * (n1 / n)
                * (1.0 - n1 / n)
                * ((n - d) / (n - 1.0))
            )

    W = 0.0 if variance == 0 else (O1 - E1) / np.sqrt(variance)

    return float(W), float(O1), float(E1)