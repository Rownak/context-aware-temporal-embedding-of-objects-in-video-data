from scipy.stats import norm
import numpy as np

FRAMES_PATH = '../data/generated_frames/'
DATA_PATH = '../data/'
RESULT_PATH = '../results/'
TRAINING_DATA_PATH = '../data/campus_dist/'
EMBEDDINGS_PATH = '../data/embeddings/'

DATA_PATH = '../data/'
RESULT_PATH = '../results/'
TRAINING_DATA_PATH = '../data/campus_dist/'
EMBEDDINGS_PATH = '../data/embeddings/'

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


# Dataset
parallel = True
dataset = "synthetic"

# Neural Network Config
BATCH_SIZE = 1024
EMBEDDING_DIM = 32
NO_EPOCHS = 50
SCALE_FACTOR = 1
LEARNING_RATE = 0.03
