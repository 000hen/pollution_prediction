from src.models.gru import GRUModel
from src.models.lstm import LSTMModel
from src.models.mlp import MLPModel

MODELS = {"mlp": MLPModel, "lstm": LSTMModel, "gru": GRUModel}
