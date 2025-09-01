from scipy.stats import norm
import numpy as np

FRAMES_PATH = '../data/generated_frames/'
DATA_PATH = '../data/'
DIST_PATH = DATA_PATH+'campus_dist/'

TOTAL_OBJECTS=97
TOTAL_FRAMES=495
FRAMES_PER_TIME=40
TOTAL_TIMESTEPS=13
#TOTAL_TIMESTEPS=int(TOTAL_FRAMES/FRAMES_PER_TIME)
MAX_DIST=1200.0
STDEV_FRAMES = 500
NORM_SCALE=1
normalize = norm(0.0, MAX_DIST*NORM_SCALE)
maxMin = np.array([0.0,MAX_DIST*NORM_SCALE])
maxMin = normalize.pdf(maxMin)

# Neural Network Config
BATCH_SIZE = 128
EMBEDDING_DIM = 20