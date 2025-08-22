import random

class Dice:
    def __init__(self):
        self.values = [0, 0, 0, 0, 0]
        self.roll_count = 0

        self.roll([False, False, False, False, False])  # Initial roll to set values

    def roll(self, keep=None):

        if self.roll_count >= 3:
            raise ValueError("No rolls left")

        #keep is a list of booleans indicating which dice to keep
        if keep is None or self.roll_count == 0:
            keep = [False, False, False, False, False]
        for i in range(5):
            if not keep[i]:
                self.values[i] = random.randint(1, 6)

        self.roll_count += 1

        self.values.sort()
        return self.values
    
    def reset(self):
        self.roll_count = 0
        self.roll([False, False, False, False, False])
        return self.values
    

        