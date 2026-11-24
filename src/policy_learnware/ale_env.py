"""SpaceInvaders m0/m1 with the same decision and image interface for training and review."""
import ale_py
import cv2
import numpy as np


ACTION_CODES = (0, 1, 3, 4, 11, 12)
FRAME_SKIP = 4
HORIZON = 27_000
STICKY = 0.25


def preprocess(rgb):
    small = cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


class SpaceInvaders:
    def __init__(self, mode, seed):
        self.ale = ale_py.ALEInterface()
        self.ale.setInt("random_seed", int(seed))
        self.ale.setInt("frame_skip", 1)
        self.ale.setInt("max_num_frames_per_episode", HORIZON * FRAME_SKIP)
        self.ale.setFloat("repeat_action_probability", STICKY)
        self.ale.loadROM(str(ale_py.roms.get_rom_path("space_invaders")))
        self.ale.setMode(mode)
        self.ale.setDifficulty(0)
        if tuple(map(int, self.ale.getMinimalActionSet())) != ACTION_CODES:
            raise ValueError("unexpected SpaceInvaders action map")

    def reset(self):
        self.ale.reset_game()
        self.rgb = self.ale.getScreenRGB()
        self.stack = np.repeat(preprocess(self.rgb)[None], 4, axis=0)
        return self.stack

    def step(self, action):
        reward = 0
        for _ in range(FRAME_SKIP):
            previous = self.rgb
            reward += self.ale.act(ACTION_CODES[action])
            self.rgb = self.ale.getScreenRGB()
            if self.ale.game_over():
                break
        frame = preprocess(np.maximum(previous, self.rgb))
        self.stack = np.concatenate((self.stack[1:], frame[None]))
        terminal = self.ale.game_over(with_truncation=False)
        return self.stack, reward, terminal, self.ale.game_over() and not terminal
