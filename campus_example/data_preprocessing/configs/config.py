from scipy.stats import norm
import numpy as np


DATA_PATH = '../data/'
RESULT_PATH = '../results/'
TRAINING_DATA_PATH = '../data/campus_dist/'
EMBEDDINGS_PATH = '../data/embeddings/'
FRAMES_PATH = '../data/generated_frames/'
DIST_PATH = DATA_PATH+'campus_dist/'


TOTAL_OBJECTS=97
TOTAL_FRAMES=495
FRAMES_PER_TIME=40
TOTAL_TIMESTEPS=13
MAX_DIST=1200.0
STDEV_FRAMES = 500
NORM_SCALE=1
normalize = norm(0.0, MAX_DIST*NORM_SCALE)
maxMin = np.array([0.0,MAX_DIST*NORM_SCALE])
maxMin = normalize.pdf(maxMin)
# Neural Network Config


# Dataset
parallel = True
dataset = "synthetic"

# Neural Network Config
BATCH_SIZE = 1024
EMBEDDING_DIM = 32
NO_EPOCHS = 100
SCALE_FACTOR = 1
LEARNING_RATE = 0.03

