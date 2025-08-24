from typing import Dict, List
from game.dice import Dice
from game.specificScorecards import ChooseScorecard, DownScorecard, FreeScorecard, UpScorecard


class Jamb:

    def __init__(self):

        self.dice = Dice()

        self.scorecards = {
            'down': DownScorecard(),
            'up': UpScorecard(),
            'free': FreeScorecard(),
            'choose': ChooseScorecard()
        }

    def reset(self):
        self.dice = Dice()

        self.scorecards = {
            'down': DownScorecard(),
            'up': UpScorecard(),
            'free': FreeScorecard(),
            'choose': ChooseScorecard()
        }

    def roll(self, keep=None):

        #dont allow roll if only choose categories are left to score
        if all(sc.completed for name, sc in self.scorecards.items() if name != 'choose') and self.scorecards["choose"]._chosen is None:
            choose_sc = self.scorecards.get('choose')
            if choose_sc and choose_sc.completed:
                raise ValueError("All scorecards are completed; cannot roll")
            elif choose_sc and not choose_sc.completed:
                raise ValueError("Rolling is disabled because only 'choose' scorecard remains to be scored")

        return self.dice.roll(keep)
    
    def score(self, category: str, scorecard_type: str) -> int:
        if scorecard_type not in self.scorecards:
            raise ValueError("Invalid scorecard type")
        
        if self.scorecards['choose']._chosen is not None and scorecard_type != 'choose':
            raise ValueError("Must score the chosen category in 'choose' scorecard before scoring others")

        return self.scorecards[scorecard_type].fill(category, self.dice)
    
    def allowed_scores(self) -> Dict[str, List[str]]:
        # Return a dict of scorecard type to list of allowed categories
        allowed = {stype: sc.allowed_scores(self.dice) for stype, sc in self.scorecards.items()}
        # If a category has been chosen for the 'choose' scorecard, other scorecards cannot be scored until it is resolved
        choose_sc = self.scorecards.get('choose')
        if choose_sc and getattr(choose_sc, '_chosen', None) is not None:
            for stype in list(allowed.keys()):
                if stype != 'choose':
                    allowed[stype] = []
            # ensure choose only allows the chosen category
            allowed['choose'] = [choose_sc._chosen]
        return allowed
    
    def total_score(self) -> int:
        return sum(
            (sc.sum1 or 0) + (sc.sum2 or 0) + (sc.sum3 or 0)
            for sc in self.scorecards.values()
        )