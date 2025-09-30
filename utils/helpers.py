import time

class FPSCounter:
    def __init__(self):
        self.start_time = time.time()
        self.frames = 0       # fix: use 'frames' consistently

    def update(self):
        self.frames += 1

    def get_fps(self):
        elapsed = time.time() - self.start_time
        return self.frames / elapsed if elapsed > 0 else 0
