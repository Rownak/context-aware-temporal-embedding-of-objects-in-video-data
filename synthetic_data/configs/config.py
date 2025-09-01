from scipy.stats import norm
import numpy as np

FRAMES_PATH = '../data/generated_frames/'
DATA_PATH = '../data/'
DIST_PATH = DATA_PATH+'synthetic_distance_dist/'
RESULT_PATH = '../results/'
TRAINING_DATA_PATH = '../data/synthetic_distance_dist/'
EMBEDDINGS_PATH = '../data/embeddings/'

TOTAL_OBJECTS=40
FRAMES_PER_TIME=150
TOTAL_FRAMES=1500
TOTAL_TIMESTEPS=int(TOTAL_FRAMES/FRAMES_PER_TIME)
MAX_DIST=1200.0
STDEV_FRAMES = 500
NORM_SCALE=1
normalize = norm(0.0, MAX_DIST*NORM_SCALE)
maxMin = np.array([0.0,MAX_DIST*NORM_SCALE])
maxMin = normalize.pdf(maxMin)

PLOT_DIR= "dataset/synthetic_data/plottings/"

# Dataset
parallel = True
dataset = "synthetic"

# Neural Network Config
BATCH_SIZE = 1024
EMBEDDING_DIM = 32
NO_EPOCHS = 100
SCALE_FACTOR = 1
LEARNING_RATE = 0.03
