import random

from classes.field_side import FieldSide
from classes.player_agent import PlayerAgent
from classes.trainer_action import TrainerAction


class RandomAgent(PlayerAgent):
    """Chooses uniformly from the legal actions."""

    def choose_action(self, opponent: FieldSide) -> TrainerAction:
        return random.choice(self.available_actions(opponent))