import gymnasium as gym
from typing import Optional, Any, Dict
import numpy as np
from game.Jamb import Jamb
from gymnasium import spaces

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

        # MultiDiscrete action space, later think about the only discrete spaces
        self.action_space = spaces.Discrete(
            3 * 2**5 * self.num_scorecards * self.num_categories
        )

        # Observation space
        self.observation_space = spaces.Dict({
            "dice_count": spaces.Box(low=0, high=5, shape=(6,), dtype=np.int8),
            "roll_count": spaces.Discrete(self.max_rolls + 1),  # 0 to max_rolls
            "scorecards": spaces.Box(low=-1, high=100, shape=(self.num_scorecards, self.num_categories), dtype=np.int16),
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
                self.game.roll(dice_keep)
                reward = 0 #TODO later maybe add something
        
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
                
                self.game.scorecards["choose"].select(category_name, self.game.dice)
                self.choose_locked = True
                reward = 0 #TODO later maybe add something
       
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
                reward = points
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

        choose_sc = self.game.scorecards["choose"]
        if choose_sc._chosen is not None:
            chosen_idx = list(choose_sc.categories.keys()).index(choose_sc._chosen)
        else:
            chosen_idx = -1

        return {
            "dice_count": dice_count,
            "roll_count": roll_count,
            "scorecards": scorecards_array,
            "choose_locked": chosen_idx + 1  # +1 to make it non-negative
        }

    def _transform_action(self, action: int):
        """
        Transform a flattened action integer into structured components:
        [action_type, dice_keep (list of 5), scorecard_idx, category_idx]
        """

        dice_keep_size = 2**5  # 5 dice, each keep/not keep
        num_scorecards = self.num_scorecards
        num_categories = self.num_categories

        # Step 1: decode action_type
        action_type = action // (dice_keep_size * num_scorecards * num_categories)
        rem = action % (dice_keep_size * num_scorecards * num_categories)

        # Step 2: decode dice_keep index
        dice_keep_index = rem // (num_scorecards * num_categories)
        rem = rem % (num_scorecards * num_categories)

        # Step 3: decode scorecard index
        scorecard_idx = rem // num_categories

        # Step 4: decode category index
        category_idx = rem % num_categories

        # Step 5: convert dice_keep_index to list of 5 binary values
        dice_keep = [(dice_keep_index >> i) & 1 for i in range(5)]

        return [action_type, dice_keep, scorecard_idx, category_idx]



