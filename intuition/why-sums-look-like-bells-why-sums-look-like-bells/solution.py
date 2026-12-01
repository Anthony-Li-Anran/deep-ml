import numpy as np

def bell_for_sum(dice, sides):
    # dice: how many dice are rolled and added up
    # sides: how many sides each die has, numbered 1 to sides
    # return [centre, width]: the mean of the total and its standard deviation
    centre = dice * (sides + 1) / 2
    width = np.sqrt(dice * (sides**2 - 1) / 12)

    return [centre, width]

