import numpy as np
from ordpy import ordinal_distribution

# --- SHANNON ENTROPY --- #

def shannon_entropy(x: np.ndarray) -> float:
  x = x[x > 0] 
  return -np.sum(x * np.log(x))

def normalized_shannon_entropy(x: np.ndarray) -> float:
  return shannon_entropy(x) / np.log(len(x))

# --- RENYI ENTROPY -- #

def renyi_entropy(x: np.ndarray, q: float) -> float:
  if q <=0:
    raise ValueError("q must be greater than 0")
  if q == 1:
    raise ValueError("q must be different from 1")  
  
  return (1 / (1 - q)) * np.log(np.sum(x ** q))

def normalized_renyi_entropy(x: np.ndarray, q: float) -> float:
  return renyi_entropy(x, q) / np.log(len(x))

# --- TSALLIS ENTROPY ---
def tsallis_entropy(x: np.ndarray, q: float) -> float:
  if q == 1:
    raise ValueError("q must be different from 1")
  return (1 / (q - 1)) * (np.sum(x - x ** q))

def normalized_tsallis_entropy(x: np.ndarray,  q: float) -> float:
  return tsallis_entropy(x, q) * ((q - 1) / (1 - len(x)**(1-q)))
  
