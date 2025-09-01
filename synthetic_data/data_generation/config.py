from scipy.stats import norm
import numpy as np

FRAMES_PATH = '../data/generated_frames/'
DATA_PATH = '../data/'

TOTAL_OBJECTS=40
FRAMES_PER_TIME=300
TOTAL_FRAMES=3000
TOTAL_TIMESTEPS=int(TOTAL_FRAMES/FRAMES_PER_TIME)
DIAGONAL_DIST=1200.0
NORM_SCALE=1
normalize = norm(0.0, DIAGONAL_DIST*NORM_SCALE)
maxMin = np.array([0.0,DIAGONAL_DIST*NORM_SCALE])
maxMin = normalize.pdf(maxMin)

PLOT_DIR= "dataset/synthetic_data/plottings/"

# Neural Network Config
BATCH_SIZE = 128
EMBEDDING_DIM = 20