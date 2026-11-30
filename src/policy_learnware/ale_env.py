"""Atari source tasks with one decision and image protocol for training and review."""
import ale_py
from ale_py.roms import get_rom_path
import cv2
import numpy as np


ACTION_CODES = (0, 1, 3, 4, 11, 12)
GAME_ACTIONS = {"space_invaders": ACTION_CODES, "breakout": (0, 1, 3, 4)}
FRAME_SKIP = 4
HORIZON = 27_000
STICKY = 0.25


def preprocess(rgb):
    small = cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


class AtariGame:
    def __init__(self, game, mode, seed):
        self.action_codes = GAME_ACTIONS[game]
        self.auto_serve = game == "breakout"
        self.ale = ale_py.ALEInterface()
        self.ale.setInt("random_seed", int(seed))
        self.ale.setInt("frame_skip", 1)
        self.ale.setInt("max_num_frames_per_episode", HORIZON * FRAME_SKIP)
        self.ale.setFloat("repeat_action_probability", STICKY)
        self.ale.loadROM(str(get_rom_path(game)))
        self.ale.setMode(mode)
        self.ale.setDifficulty(0)
        if tuple(map(int, self.ale.getMinimalActionSet())) != self.action_codes:
            raise ValueError(f"unexpected {game} action map")

    def reset(self):
        self.ale.reset_game()
        self.rgb = self.ale.getScreenRGB()
        self.stack = np.repeat(preprocess(self.rgb)[None], 4, axis=0)
        return self.stack

    def step(self, action):
        # Breakout's ball-Y register is zero while awaiting a serve. Retry if
        # sticky actions ignored FIRE. Each attempt counts as a normal decision.
        serve = self.auto_serve and self.ale.getRAM()[101] == 0
        self.executed_action = 1 if serve else action
        reward = 0
        for _ in range(FRAME_SKIP):
            previous = self.rgb
            reward += self.ale.act(self.action_codes[self.executed_action])
            self.rgb = self.ale.getScreenRGB()
            if self.ale.game_over():
                break
        frame = preprocess(np.maximum(previous, self.rgb))
        self.stack = np.concatenate((self.stack[1:], frame[None]))
        terminal = self.ale.game_over(with_truncation=False)
        return self.stack, reward, terminal, self.ale.game_over() and not terminal


def make_env(game, mode, seed):
    return AtariGame(game, mode, seed)


class SpaceInvaders(AtariGame):
    def __init__(self, mode, seed):
        super().__init__("space_invaders", mode, seed)
