import gymnasium as gym
from typing import Optional, Any, Dict
import numpy as np
from game.Jamb import Jamb
from gymnasium import spaces
import numpy as np

class JambEnv(gym.Env):

    def __init__(self) -> None:
        super().__init__()

        self.game = Jamb()

        self.num_categories = 13  # Number of categories in each scorecard
        self.num_scorecards = 4   # down, up, free, choose
        self.max_rolls = 3       # Max rolls per turn
        
        # This was the og action space, but as sb3 doesnt work with Dict, we changed it 
        #self.action_space = spaces.Dict({
        #    "action_type": spaces.Discrete(3),  # 0=roll, 1=choose category, 2=score category
        #    "dice_keep": spaces.MultiBinary(5),  # For roll action: which dice to keep
        #    "scorecard": spaces.Discrete(self.num_scorecards),  # Which scorecard to use
        #    "category": spaces.Discrete(self.num_categories)   # Which category to score
        #})

        #self.action_space = spaces.Discrete(
        #    3 * 2**5 * self.num_scorecards * self.num_categories
        #)

        self.action_space = spaces.MultiDiscrete([
            3,          # action_type: 0=roll, 1=choose category, 2=score category
            2**5,       # dice_keep: encoded as integer from 0 to 31 (5 bits)
            self.num_scorecards * self.num_categories    # combined scorecard and category index
        ])

        # Observation space
        self.observation_space = spaces.Dict({
            "dice_count": spaces.Box(low=0, high=5, shape=(6,), dtype=np.int8),
            "roll_count": spaces.Discrete(self.max_rolls + 1),  # 0 to max_rolls
            "scorecards": spaces.Box(low=-1, high=100, shape=(self.num_scorecards, self.num_categories), dtype=np.int16),
            "possible_scores": spaces.Box(low=0, high=100, shape=(self.num_scorecards, self.num_categories), dtype=np.int16),
            "choose_locked": spaces.Discrete(self.num_categories + 1)  # -1 if not chosen, else index of chosen category
        })

        self.choose_locked = False  # Whether a category has been chosen in 'choose' scorecard
 
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.game.reset()
        self.choose_locked = False
        return self._get_obs(), {}
    
    def step(self, action: Any):
        
        action_type, dice_keep, scorecard_idx, category_idx = self._transform_action(action)
        
        reward = 0
        done = False
        info = {}
        truncated = False

        if action_type == 0: # Roll
            if self.game.dice.roll_count >= self.max_rolls:
                reward = -5  
                truncated = True
                info["invalid_action"] = "No rolls left"
            else:
                try:

                    #get possible scores in obs
                    #possible_scores = self._get_obs()["possible_scores"]
                    #max_possible_scores_before = possible_scores.max()

                    self.game.roll(dice_keep)

                    #possible_scores = self._get_obs()["possible_scores"]
                    #max_possible_scores_after = possible_scores.max()

                    reward = 1#(max_possible_scores_after - max_possible_scores_before) * 0.1  # small reward for increasing potential score
                except ValueError as e:
                    reward = -5
                    truncated = True
                    info["invalid_action"] = str(e)

        elif action_type == 1: # Choose category in 'choose' scorecard
            if self.choose_locked:
                reward = -5
                truncated = True
                info["invalid_action"] = "Category already chosen"
            elif self.game.dice.roll_count != 1:
                reward = -5
                truncated = True
                info["invalid_action"] = "Choose can only be made after first roll"
            else:
                category_name = list(self.game.scorecards["choose"].categories.keys())[category_idx]
                
                try:
                    self.game.scorecards["choose"].select(category_name, self.game.dice)
                    self.choose_locked = True
                    reward = 1 #TODO later maybe add something
                except ValueError as e:
                    reward = -5
                    truncated = True
                    info["invalid_action"] = str(e)
       
        elif action_type == 2: # Score category
            scorecard_name = list(self.game.scorecards.keys())[scorecard_idx]
            category_name = list(self.game.scorecards[scorecard_name].categories.keys())[category_idx]

            allowed = self.game.allowed_scores()
            if scorecard_name not in allowed or category_name not in allowed[scorecard_name]:
                reward = -5
                truncated = True
                info["invalid_action"] = "Category not allowed to be scored"
            else:
                points = self.game.score(category_name, scorecard_name)

                bonus= 0
                #some special cases for rewards
                if category_name == "ones" or category_name == "twos" or category_name == "threes" or category_name == "fours" or category_name == "fives" or category_name == "sixes":
                    bonus += (points / 60) * 30
                
                if category_name == "ones":
                    if self.game.scorecards[scorecard_name].get_value("max") is not None:
                        if self.game.scorecards[scorecard_name].get_value("min") is not None:
                            bonus += (self.game.scorecards[scorecard_name].get_value("max") - self.game.scorecards[scorecard_name].get_value("min")) * points
                        else:
                            bonus += (self.game.scorecards[scorecard_name].get_value("max") - 0) * points
                    else:
                        if self.game.scorecards[scorecard_name].get_value("min") is not None:
                            bonus += (0 - self.game.scorecards[scorecard_name].get_value("min")) * points

                if category_name == "max":
                    if self.game.scorecards[scorecard_name].get_value("ones") is not None:
                        bonus += (points - 0) * self.game.scorecards[scorecard_name].get_value("ones")
                
                if category_name == "min":
                    if self.game.scorecards[scorecard_name].get_value("ones") is not None:
                        bonus += (0 - points) * self.game.scorecards[scorecard_name].get_value("ones") # 30 is max
    
                # if we have chosen a category and scored it good we get a bonus
                if scorecard_name == "choose" and self.game.scorecards["choose"]._chosen is not None and self.game.dice.roll_count > 1:
                    bonus += points 

                reward = points + bonus
                done = all(sc.completed for sc in self.game.scorecards.values())
                self.choose_locked = False  # Reset choose lock after scoring
                
        return self._get_obs(), reward, done, truncated, info
    
    def _get_obs(self) -> Dict[str, Any]:

        # Count occurrences of each dice face (1-6) in self.game.dice.values
        dice_count = np.zeros(6, dtype=np.int8)
        for val in self.game.dice.values:
            if 1 <= val <= 6:
                dice_count[val - 1] += 1
        roll_count = self.game.dice.roll_count

        scorecards_array = np.full((self.num_scorecards, self.num_categories), -1, dtype=np.int16)
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                val = sc.get_value(cat_name)
                scorecards_array[sc_idx, cat_idx] = val if val is not None else -1

        # Compute possible scores for each category in each scorecard
        possible_scores_array = np.zeros((self.num_scorecards, self.num_categories), dtype=np.int16)
        allowed = self.game.allowed_scores()
        for sc_idx, (sc_name, sc) in enumerate(self.game.scorecards.items()):
            for cat_idx, cat_name in enumerate(sc.categories.keys()):
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    possible_scores_array[sc_idx, cat_idx] = sc.score(cat_name, self.game.dice)
                else:
                    possible_scores_array[sc_idx, cat_idx] = -1

        choose_sc = self.game.scorecards["choose"]
        if choose_sc._chosen is not None:
            chosen_idx = list(choose_sc.categories.keys()).index(choose_sc._chosen)
        else:
            chosen_idx = -1

        return {
            "dice_count": dice_count,
            "roll_count": roll_count,
            "scorecards": scorecards_array,
            "possible_scores": possible_scores_array,
            "choose_locked": chosen_idx + 1  # +1 to make it non-negative
        }


    def _transform_action(self, action):
        action_type = action[0]
        dice_keep_index = action[1]
        scorecat_index = action[2]

        # dice_keep → list of 5 binary values
        dice_keep = [(dice_keep_index >> i) & 1 for i in range(5)]

        # scorecard & category
        scorecard_idx = scorecat_index // self.num_categories
        category_idx = scorecat_index % self.num_categories

        return action_type, dice_keep, scorecard_idx, category_idx
  

    def action_masks(self):
        """
        Returns a list of masks, one per subspace in MultiDiscrete.
        Each mask is a boolean array of shape = nvec[i].
        """

        # nvec = [3, 32, num_scorecards * num_categories]
        masks = []

        # ---- action_type mask ----
        # 0=roll, 1=choose, 2=score
        action_type_mask = np.array([True, True, True], dtype=bool)
        # Disable roll if max rolls reached
        if self.game.dice.roll_count >= self.max_rolls:
            action_type_mask[0] = False
        # Disable choose if already chosen or wrong roll count
        choose_sc = self.game.scorecards["choose"]
        if self.choose_locked or self.game.dice.roll_count != 1 or choose_sc._chosen is not None:
            action_type_mask[1] = False

        #Disable choosing if no categories left in choose scorecard
        if all(choose_sc.get_value(name) is not None for name in choose_sc.categories):  
            action_type_mask[1] = False
        
        # Disable scoring and rolling if only choose categories left
        allowed = self.game.allowed_scores()
        if all(len(v) == 0 for k, v in allowed.items() if k != "choose") and len(allowed.get("choose", [])) > 0 and choose_sc._chosen is None:
            action_type_mask[0] = False
            action_type_mask[2] = False

        # disable choosing
        if choose_sc._chosen is not None:
            action_type_mask[1] = False     

        masks.append(action_type_mask)

        # ---- dice_keep mask ----
        # For the dice_keep subspace (encoded as integer 0..31). If rolls are not allowed,
        # it's reasonable to mark all keeps as unavailable. Otherwise allow all keeps.
        dice_keep_mask = np.ones(2 ** 5, dtype=bool)
        if not action_type_mask[0]:
            dice_keep_mask[:] = False
        masks.append(dice_keep_mask)

        # ---- scorecard & category mask ----
        scorecat_mask = np.zeros(self.num_scorecards * self.num_categories, dtype=bool)
        idx = 0
        for sc_name, sc in self.game.scorecards.items():
            for cat_name in sc.categories.keys():
                if sc_name in allowed and cat_name in allowed[sc_name]:
                    scorecat_mask[idx] = True
                idx += 1

        masks.append(scorecat_mask)

        return masks


